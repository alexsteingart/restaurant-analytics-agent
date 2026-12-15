"""The weekly fact pack: every number the weekly summary may use, computed by fixed SQL.

The language model never computes anything. It gets this dict (as JSON), writes prose,
and a checker confirms every number in the prose appears here. Definitions match
agent/prompt.py: voided checks excluded, covers = SUM(guest_count), average check per
cover over checks with a guest count, surveys deduplicated on check_id, food cost at the
recipe cost in effect on each business date.
"""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

TRAILING_WEEKS = 4
TOP_N = 3


def _rows(con, sql: str, params: list) -> list[dict]:
    cur = con.execute(sql, params)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, (_plain(v) for v in row))) for row in cur.fetchall()]


def _plain(v):
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, date):
        return v.isoformat()
    return v


def _round(v, nd=2):
    return None if v is None else round(float(v), nd)


def _compare(cur, prior, avg) -> dict:
    """A metric this week vs last week and vs the trailing average, with the changes precomputed."""
    out = {"this_week": _round(cur), "prior_week": _round(prior), "avg_of_prior_weeks": _round(avg)}
    if cur is not None and prior:
        out["change_vs_prior"] = _round(cur - prior)
        out["change_vs_prior_pct"] = _round(100 * (cur / prior - 1))
    if cur is not None and avg:
        out["change_vs_avg_pct"] = _round(100 * (cur / avg - 1))
    return out


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    if n > 0:
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)   # n = -1: the last one
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def us_holidays(year: int) -> dict[date, str]:
    """Holidays that move restaurant traffic. Calendar knowledge, not data, so it's computed here."""
    return {date(year, 1, 1): "New Year's Day", date(year, 2, 14): "Valentine's Day",
            _nth_weekday(year, 5, 6, 2): "Mother's Day", _nth_weekday(year, 5, 0, -1): "Memorial Day",
            date(year, 7, 4): "Independence Day", _nth_weekday(year, 9, 0, 1): "Labor Day",
            _nth_weekday(year, 11, 3, 4): "Thanksgiving", date(year, 12, 24): "Christmas Eve",
            date(year, 12, 25): "Christmas Day", date(year, 12, 31): "New Year's Eve"}


def default_week_end(con) -> date:
    """The last complete Monday-Sunday week before 'today' (dataset_info.as_of_date)."""
    (today,) = con.execute("SELECT as_of_date FROM dataset_info").fetchone()
    return today - timedelta(days=(today.weekday() + 1) % 7 or 7)


def build(con, week_end: date | None = None) -> dict:
    week_end = week_end or default_week_end(con)
    if week_end.weekday() != 6:
        raise ValueError(f"week_end must be a Sunday, got {week_end:%A %Y-%m-%d}")
    start, data_end = con.execute("SELECT data_start_date, data_end_date FROM dataset_info").fetchone()
    if week_end > data_end:
        raise ValueError(f"week ending {week_end} is not complete: data runs through {data_end}")
    ws = week_end - timedelta(days=6)
    first_monday = start + timedelta(days=(7 - start.weekday()) % 7)   # first full week in the data
    if ws < first_monday:
        raise ValueError(f"week {ws} - {week_end} is not complete: data starts {start}")
    prior_s = ws - timedelta(days=7)
    trail_s = max(ws - timedelta(days=7 * TRAILING_WEEKS), first_monday)
    n_trail = (ws - trail_s).days // 7
    W = [ws, week_end]

    locs = _rows(con, "SELECT location_id, location_name FROM dim_location ORDER BY 1", [])
    facts = {
        "week": {"start": ws.isoformat(), "end": week_end.isoformat(), "start_weekday": "Monday",
                 "end_weekday": "Sunday", "label": f"{ws:%b %-d} - {week_end:%b %-d, %Y}"},
        "comparisons": {"prior_week": f"{prior_s:%b %-d} - {ws - timedelta(days=1):%b %-d}" if n_trail else None,
                        "avg_of_prior_weeks": (f"average of the {n_trail} full weeks before this one "
                                               f"({trail_s:%b %-d} - {ws - timedelta(days=1):%b %-d})")
                                              if n_trail else None,
                        "prior_weeks_averaged": n_trail,
                        "holidays_in_prior_weeks": [
                            {"date": d.isoformat(), "name": n}
                            for y in sorted({trail_s.year, ws.year}) for d, n in sorted(us_holidays(y).items())
                            if trail_s <= d < ws]},
        "holidays_this_week": [{"date": d.isoformat(), "weekday": d.strftime("%A"), "name": n}
                               for y in {ws.year, week_end.year} for d, n in sorted(us_holidays(y).items())
                               if ws <= d <= week_end],
        "top_n": TOP_N,
        "data_notes": [],
        "locations": {},
    }

    # Weekly sales / covers / average check per location for this week, last week and the trailing weeks.
    weekly = _rows(con, """
        SELECT location_id, date_trunc('week', business_date)::DATE AS wk,
               sum(net_sales) AS sales, sum(guest_count) AS covers, count(*) AS checks,
               sum(net_sales) FILTER (WHERE guest_count IS NOT NULL)
                 / sum(guest_count) FILTER (WHERE guest_count IS NOT NULL) AS avg_check
        FROM fct_check WHERE status <> 'void' AND business_date BETWEEN ? AND ?
        GROUP BY ALL""", [trail_s, week_end])

    labor_wk = _rows(con, """
        SELECT location_id, date_trunc('week', business_date)::DATE AS wk, sum(labor_cost) AS labor,
               sum(hours_worked) AS hours
        FROM fct_labor_shift WHERE business_date BETWEEN ? AND ? GROUP BY ALL""", [trail_s, week_end])

    def series(rows, loc, col):
        by = {r["wk"]: r[col] for r in rows if r["location_id"] == loc}
        cur, prior = by.get(ws.isoformat()), by.get(prior_s.isoformat())
        trail = [by[k] for k in by if k < ws.isoformat() and by[k] is not None]
        return cur, prior, (sum(trail) / len(trail) if trail else None)

    for loc in locs:
        lid, name = loc["location_id"], loc["location_name"]
        f = {}
        sales, covers = series(weekly, lid, "sales"), series(weekly, lid, "covers")
        f["sales"] = _compare(*sales)
        f["covers"] = _compare(*covers)
        f["average_check_per_cover"] = _compare(*series(weekly, lid, "avg_check"))
        f["checks"] = _compare(*series(weekly, lid, "checks"))

        # Days: open days, the busiest day, and days closed that are normally open.
        days = _rows(con, """
            SELECT business_date AS day, dayname(business_date) AS weekday, sum(net_sales) AS sales,
                   sum(guest_count) AS covers
            FROM fct_check WHERE status <> 'void' AND location_id = ? AND business_date BETWEEN ? AND ?
            GROUP BY ALL ORDER BY sales DESC""", [lid, *W])
        f["days_open"] = len(days)
        if days:
            f["busiest_day"] = {"date": days[0]["day"], "weekday": days[0]["weekday"],
                                "sales": _round(days[0]["sales"]), "covers": days[0]["covers"]}
        usual = _rows(con, """
            SELECT DISTINCT dayname(business_date) AS weekday FROM fct_check
            WHERE location_id = ? AND business_date BETWEEN ? AND ?""", [lid, trail_s, ws - timedelta(days=1)])
        usual_days = {u["weekday"] for u in usual}
        open_days = {d["day"] for d in days}
        closed = [(ws + timedelta(days=i)) for i in range(7)]
        closed = [d for d in closed if d.isoformat() not in open_days and d.strftime("%A") in usual_days]
        f["closed_on_normally_open_days"] = [{"date": d.isoformat(), "weekday": d.strftime("%A")} for d in closed]

        f["by_service_period"] = [
            {k: _round(v) if k == "sales" else v for k, v in r.items()}
            for r in _rows(con, """
                SELECT service_period, sum(net_sales) AS sales, sum(guest_count) AS covers
                FROM fct_check WHERE status <> 'void' AND location_id = ? AND business_date BETWEEN ? AND ?
                GROUP BY ALL ORDER BY sales DESC""", [lid, *W])]

        # Labor (hourly wages only, as the agent defines it).
        lab = series(labor_wk, lid, "labor")
        f["labor_cost"] = _compare(*lab)
        pct = lambda l, s: None if l is None or not s else 100 * l / s
        f["labor_pct_of_sales"] = {"this_week": _round(pct(lab[0], sales[0])),
                                   "prior_week": _round(pct(lab[1], sales[1]))}
        (hours, ot, missing), = con.execute("""
            SELECT sum(hours_worked), sum(overtime_hours), count(*) FILTER (WHERE clock_out IS NULL)
            FROM fct_labor_shift WHERE location_id = ? AND business_date BETWEEN ? AND ?""", [lid, *W]).fetchall()
        f["labor_hours"] = _compare(*series(labor_wk, lid, "hours"))
        f["overtime_hours"] = _round(ot)
        f["shifts_missing_clock_out"] = missing
        if missing:
            facts["data_notes"].append(f"{name}: {missing} shift(s) this week have no clock-out, so their "
                                       "hours and cost are missing and labor is understated.")

        # Food cost at the recipe cost in effect on each date.
        fc = _rows(con, """
            SELECT date_trunc('week', c.business_date)::DATE AS wk,
                   sum(i.quantity * rc.unit_cost) AS food_cost, sum(i.net_amount) AS food_sales
            FROM fct_check_item i JOIN fct_check c USING (check_id) JOIN dim_menu_item m ON m.item_id = i.item_id
            JOIN dim_recipe_cost rc ON rc.item_id = i.item_id
             AND c.business_date BETWEEN rc.effective_from AND coalesce(rc.effective_to, DATE '9999-12-31')
            WHERE c.status <> 'void' AND m.category = 'food' AND c.location_id = ? AND c.business_date BETWEEN ? AND ?
            GROUP BY ALL""", [lid, prior_s, week_end])
        fcw = {r["wk"]: r for r in fc}
        cur_fc, pri_fc = fcw.get(ws.isoformat()), fcw.get(prior_s.isoformat())
        f["food_cost"] = {
            "this_week": _round(cur_fc and cur_fc["food_cost"]),
            "pct_of_food_sales_this_week": _round(cur_fc and 100 * cur_fc["food_cost"] / cur_fc["food_sales"]),
            "pct_of_food_sales_prior_week": _round(pri_fc and 100 * pri_fc["food_cost"] / pri_fc["food_sales"]),
            "basis": "recipe (theoretical) cost; actual cost from purchases and inventory is not in the data",
        }
        f["recipe_cost_changes_this_week"] = [
            {**r, "old_cost": _round(r["old_cost"]), "new_cost": _round(r["new_cost"]),
             "food_cost_pct_now": _round(r["food_cost_pct_now"], 1)}
            for r in _rows(con, """
                SELECT * FROM (
                  SELECT m.item_name, rc.effective_from AS effective,
                         lag(rc.unit_cost) OVER (PARTITION BY rc.item_id ORDER BY rc.effective_from) AS old_cost,
                         rc.unit_cost AS new_cost, 100 * rc.unit_cost / m.menu_price AS food_cost_pct_now
                  FROM dim_recipe_cost rc JOIN dim_menu_item m USING (item_id) WHERE m.location_id = ?)
                WHERE old_cost IS NOT NULL AND effective BETWEEN ? AND ?""", [lid, *W])]
        f["menu_price_changes_this_week"] = [
            {**r, "new_price": _round(r["new_price"]), "old_price": _round(r["old_price"])}
            for r in _rows(con, """
                SELECT n.item_name, n.active_from AS effective, o.menu_price AS old_price, n.menu_price AS new_price
                FROM dim_menu_item n JOIN dim_menu_item o
                  ON o.location_id = n.location_id AND o.item_name = n.item_name AND o.active_to = n.active_from - 1
                WHERE n.location_id = ? AND n.active_from BETWEEN ? AND ?""", [lid, *W])]

        # Menu: top dishes by sales (grouped by name: a price change creates a new item_id) and top drinks.
        f["top_dishes_by_sales"] = [
            {**r, "sales": _round(r["sales"])} for r in _rows(con, """
                SELECT m.item_name, sum(i.net_amount) AS sales, sum(i.quantity) AS sold
                FROM fct_check_item i JOIN fct_check c USING (check_id) JOIN dim_menu_item m ON m.item_id = i.item_id
                WHERE c.status <> 'void' AND m.category = 'food' AND c.location_id = ? AND c.business_date BETWEEN ? AND ?
                GROUP BY 1 ORDER BY sales DESC LIMIT ?""", [lid, *W, TOP_N])]
        f["top_drinks_by_number_sold"] = _rows(con, """
            SELECT m.item_name, sum(i.quantity) AS sold
            FROM fct_check_item i JOIN fct_check c USING (check_id) JOIN dim_menu_item m ON m.item_id = i.item_id
            WHERE c.status <> 'void' AND m.category = 'beverage' AND c.location_id = ? AND c.business_date BETWEEN ? AND ?
            GROUP BY 1 ORDER BY sold DESC LIMIT ?""", [lid, *W, TOP_N])

        # Comps and voids.
        comps = _rows(con, """
            SELECT i.comp_reason AS reason, sum(i.comp_amount) AS amount, count(*) AS items
            FROM fct_check_item i JOIN fct_check c USING (check_id)
            WHERE c.status <> 'void' AND i.comp_amount > 0 AND c.location_id = ? AND c.business_date BETWEEN ? AND ?
            GROUP BY 1 ORDER BY amount DESC""", [lid, *W])
        f["comps"] = {"total": _round(sum(r["amount"] for r in comps)),
                      "top_reasons": [{**r, "amount": _round(r["amount"])} for r in comps[:TOP_N]]}
        (vn, vamt), = con.execute("""
            SELECT count(*), coalesce(sum(net_sales), 0) FROM fct_check
            WHERE status = 'void' AND location_id = ? AND business_date BETWEEN ? AND ?""", [lid, *W]).fetchall()
        f["voided_checks"] = {"count": vn, "amount": _round(vamt), "note": "excluded from sales and covers"}

        # Private events (outliers for average check).
        ev = _rows(con, """
            SELECT business_date AS date, guest_count AS guests, net_sales AS sales FROM fct_check
            WHERE status <> 'void' AND order_type = 'private_event' AND location_id = ? AND business_date BETWEEN ? AND ?""",
                   [lid, *W])
        f["private_events"] = [{**e, "sales": _round(e["sales"])} for e in ev]

        # Reservations.
        (booked, completed, no_shows, cancelled), = con.execute("""
            SELECT sum(party_size) FILTER (WHERE status <> 'cancelled'),
                   count(*) FILTER (WHERE status = 'completed'), count(*) FILTER (WHERE status = 'no_show'),
                   count(*) FILTER (WHERE status = 'cancelled')
            FROM fct_reservation WHERE location_id = ? AND reservation_date BETWEEN ? AND ?""", [lid, *W]).fetchall()
        f["reservations"] = {"booked_covers_not_cancelled": booked, "completed": completed, "no_shows": no_shows,
                             "cancelled": cancelled,
                             "no_show_rate_pct": _round(100 * no_shows / (completed + no_shows))
                             if (completed or no_shows) else None}

        # Surveys, deduplicated on check_id (keep the earliest submission).
        (resp, dupes, overall, service, food, nps), = con.execute("""
            WITH s AS (SELECT * FROM fct_guest_survey WHERE location_id = ? AND visit_date BETWEEN ? AND ?),
            d AS (SELECT * FROM s QUALIFY row_number() OVER (PARTITION BY check_id ORDER BY submitted_at) = 1)
            SELECT count(*), (SELECT count(*) FROM s) - count(*), avg(overall_score), avg(service_score),
                   avg(food_score),
                   100.0 * (count(*) FILTER (WHERE likelihood_to_recommend >= 9)
                            - count(*) FILTER (WHERE likelihood_to_recommend <= 6))
                         / nullif(count(likelihood_to_recommend), 0)
            FROM d""", [lid, *W]).fetchall()
        f["surveys"] = {"responses": resp, "duplicate_submissions_removed": dupes,
                        "avg_overall": _round(overall), "avg_service": _round(service), "avg_food": _round(food),
                        "nps": _round(nps, 1),
                        "lowest_rated_comments": _rows(con, """
                            WITH d AS (SELECT * FROM fct_guest_survey WHERE location_id = ? AND visit_date BETWEEN ? AND ?
                                       QUALIFY row_number() OVER (PARTITION BY check_id ORDER BY submitted_at) = 1)
                            SELECT visit_date, overall_score, comment FROM d
                            WHERE comment IS NOT NULL AND comment <> '' ORDER BY overall_score, submitted_at LIMIT ?""",
                                                         [lid, *W, TOP_N])}
        if resp and resp < 20:
            facts["data_notes"].append(f"{name}: only {resp} survey responses this week, so survey averages "
                                       "and NPS are noisy.")

        # Staff changes.
        f["staff_hired_this_week"] = _rows(con, """
            SELECT first_name || ' ' || last_name AS name, role, hire_date FROM dim_employee
            WHERE location_id = ? AND hire_date BETWEEN ? AND ?""", [lid, *W])
        f["staff_left_this_week"] = _rows(con, """
            SELECT first_name || ' ' || last_name AS name, role, termination_date FROM dim_employee
            WHERE location_id = ? AND termination_date BETWEEN ? AND ?""", [lid, *W])

        facts["locations"][name] = f

    tot = lambda key, col: sum(facts["locations"][n][key][col] or 0 for n in facts["locations"])
    facts["group_total"] = {
        "sales": _compare(tot("sales", "this_week"), tot("sales", "prior_week"),
                          tot("sales", "avg_of_prior_weeks")),
        "covers": _compare(tot("covers", "this_week"), tot("covers", "prior_week"),
                           tot("covers", "avg_of_prior_weeks")),
    }
    if (data_end - week_end).days < 7:
        facts["data_notes"].append("Surveys arrive hours to days after a visit, so this week's survey counts "
                                   "may still grow.")
    return facts
