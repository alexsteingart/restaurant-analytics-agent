#!/usr/bin/env python3
"""Build the mock restaurant warehouse at warehouse/restaurant.duckdb.

    .venv/bin/python warehouse/generate.py

Deterministic: one seeded RNG, consumed in a fixed order, so the same SEED
always produces the same rows. Eval gold answers are SQL, not numbers, so
changing the seed changes the answers but never breaks the evals.

How the data is made (the causal story, in order):
  1. Demand: forecast covers per location / date / service period from
     base x day-of-week x season x holiday, then actual = forecast x noise.
  2. Staffing: schedule hourly staff from the *forecast* (managers can't see
     the noise). Servers sometimes call out. So actual covers per server
     varies night to night -- that is the lever for service scores.
  3. Checks: split actual covers into parties, assign each party to the
     least-loaded server on shift. Each server has an upsell factor that
     raises the odds of appetizers, desserts, extra drinks and pricier
     bottles -> server-level differences in average check.
  4. Surveys: a share of reservation guests respond. Service score falls
     as that server's covers-per-shift rises above target.
  5. Labor: punches from the schedule; weekly overtime (Mon-Sun, >40h, 1.5x).
  6. Messy data, injected on purpose and documented in docs/data_model.md.
"""
from __future__ import annotations

import csv
import math
import random
import sys
import tempfile
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path

import duckdb

SEED = 20261130
DATA_START = date(2026, 9, 1)
DATA_END = date(2026, 11, 29)
AS_OF = date(2026, 11, 30)  # a Monday; "last Saturday" = 2026-11-28
TAX_RATE = 0.08875  # NYC combined sales tax
TIPPED_CASH_WAGE = 11.35  # NY tipped food-service cash wage, 2026 (approximate)

LABOR_DAY = date(2026, 9, 7)
LABOR_DAY_WEEKEND = {date(2026, 9, 5), date(2026, 9, 6)}
THANKSGIVING = date(2026, 11, 26)
POST_THANKSGIVING = {date(2026, 11, 27): 0.72, date(2026, 11, 28): 0.78, date(2026, 11, 29): 0.80}
BUYOUT_DATE = date(2026, 10, 17)
BUYOUT_GUESTS = 60
CACIO_PRICE_CHANGE = date(2026, 10, 15)
LINE_COOK_HIRE = date(2026, 11, 2)

HALYARD, SORREL = 1, 2
HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "restaurant.duckdb"
SCHEMA_PATH = HERE / "schema.sql"

rng = random.Random(SEED)


# ----------------------------------------------------------------------------- helpers

def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def money(x):
    return round(x + 1e-9, 2)


def poisson(lam):
    if lam <= 0:
        return 0
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def at(d: date, hours: float) -> datetime:
    """Timestamp `hours` after midnight of d (hours may exceed 24)."""
    return datetime.combine(d, time()) + timedelta(minutes=round(hours * 60))


def dates():
    d = DATA_START
    while d <= DATA_END:
        yield d
        d += timedelta(days=1)


def week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())


# ----------------------------------------------------------------------------- locations

LOCATIONS = [
    (HALYARD, "Halyard", "Seafood fine dining", "Flatiron", "New York", 110, date(2019, 4, 10),
     "Dinner Tue-Sun 5:30pm-10:30pm (last seating); brunch Sat-Sun 11am-2:30pm; closed Monday. "
     "Thanksgiving: prix fixe only, 1pm-8pm."),
    (SORREL, "Sorrel Trattoria", "Casual Italian", "West Village", "New York", 72, date(2021, 6, 3),
     "Lunch Mon-Fri 11:30am-3pm; dinner daily 5pm-11pm (last seating 10:45pm). "
     "No lunch on Labor Day. Closed Thanksgiving."),
]
OPENED = {row[0]: row[6] for row in LOCATIONS}


def service_periods(loc, d):
    dow = d.weekday()  # Mon=0
    if loc == HALYARD:
        if d == THANKSGIVING:
            return ["dinner"]
        if dow == 0:
            return []
        return ["brunch", "dinner"] if dow >= 5 else ["dinner"]
    if d == THANKSGIVING:
        return []
    return ["lunch", "dinner"] if dow < 5 and d != LABOR_DAY else ["dinner"]


BASE_COVERS = {(HALYARD, "dinner"): 165, (HALYARD, "brunch"): 115,
               (SORREL, "dinner"): 145, (SORREL, "lunch"): 70}
DOW_MULT = {
    "dinner": {0: 0.72, 1: 0.78, 2: 0.88, 3: 1.00, 4: 1.25, 5: 1.35, 6: 0.92},
    "lunch": {0: 0.90, 1: 0.95, 2: 1.00, 3: 1.05, 4: 1.10},
    "brunch": {5: 1.00, 6: 1.10},
}
BAR_SHARE = {(HALYARD, "dinner"): 0.10, (HALYARD, "brunch"): 0.04,
             (SORREL, "dinner"): 0.16, (SORREL, "lunch"): 0.06}


def forecast_covers(loc, d, period):
    if loc == HALYARD and d == THANKSGIVING:
        return 175.0
    season = 0.90 + 0.18 * (d - DATA_START).days / (DATA_END - DATA_START).days
    holiday = 1.0
    if d in LABOR_DAY_WEEKEND:
        holiday = 0.82
    elif d == LABOR_DAY:
        holiday = 0.60
    elif d == THANKSGIVING - timedelta(days=1):
        holiday = 0.80 if period == "lunch" else 0.92
    elif d in POST_THANKSGIVING:
        holiday = POST_THANKSGIVING[d] * (0.8 if period == "lunch" else 1.0)
    return BASE_COVERS[(loc, period)] * DOW_MULT[period][d.weekday()] * season * holiday


# ----------------------------------------------------------------------------- menu

L, D, B, LD, BD = "lunch", "dinner", "brunch", "lunch,dinner", "brunch,dinner"
# (location, name, category, subcategory, price, unit_cost, periods, active_from, active_to, weight)
MENU_SPEC = [
    (HALYARD, "Oysters (half dozen)", "food", "appetizer", 28, 10.5, BD, None, None, 3),
    (HALYARD, "Hamachi Crudo", "food", "appetizer", 26, 8.0, D, None, None, 2.5),
    (HALYARD, "Lobster Bisque", "food", "appetizer", 22, 6.0, D, None, None, 2),
    (HALYARD, "Grilled Octopus", "food", "appetizer", 27, 8.0, D, None, None, 2),
    (HALYARD, "Little Gem Salad", "food", "appetizer", 19, 4.5, BD, None, None, 1.5),
    (HALYARD, "Pastry Basket", "food", "appetizer", 14, 3.5, B, None, None, 2),
    (HALYARD, "Roasted Halibut", "food", "entree", 54, 17.0, D, None, None, 3),
    (HALYARD, "Black Bass", "food", "entree", 48, 14.0, D, None, None, 2.5),
    (HALYARD, "Diver Scallops", "food", "entree", 52, 16.0, D, None, None, 2.5),
    (HALYARD, "Butter-Poached Lobster", "food", "entree", 72, 28.0, D, None, None, 1.5),
    (HALYARD, "Dry-Aged Ribeye", "food", "entree", 68, 24.0, D, None, None, 1.5),
    (HALYARD, "Wild Mushroom Risotto", "food", "entree", 38, 8.0, D, None, None, 1),
    (HALYARD, "Lobster Benedict", "food", "entree", 34, 12.0, B, None, None, 3),
    (HALYARD, "Smoked Salmon Plate", "food", "entree", 28, 8.0, B, None, None, 2),
    (HALYARD, "Crab Omelette", "food", "entree", 29, 9.0, B, None, None, 2),
    (HALYARD, "Brioche French Toast", "food", "entree", 22, 4.0, B, None, None, 1.5),
    (HALYARD, "Pommes Puree", "food", "side", 14, 2.5, D, None, None, 2),
    (HALYARD, "Charred Broccolini", "food", "side", 13, 3.0, D, None, None, 2),
    (HALYARD, "Hen of the Woods", "food", "side", 16, 5.0, D, None, None, 1),
    (HALYARD, "Chocolate Tart", "food", "dessert", 16, 3.5, D, None, None, 2),
    (HALYARD, "Lemon Posset", "food", "dessert", 15, 3.0, BD, None, None, 2),
    (HALYARD, "Cheese Plate", "food", "dessert", 21, 7.0, D, None, None, 1),
    (HALYARD, "Thanksgiving Prix Fixe", "food", "prix_fixe", 165, 48.0, D, THANKSGIVING, THANKSGIVING, 0),
    (HALYARD, "Sancerre (glass)", "beverage", "wine_glass", 21, 5.5, BD, None, None, 3),
    (HALYARD, "Chablis 1er Cru (glass)", "beverage", "wine_glass", 26, 7.5, D, None, None, 2),
    (HALYARD, "Champagne (glass)", "beverage", "wine_glass", 28, 8.0, BD, None, None, 2),
    (HALYARD, "Pinot Noir (glass)", "beverage", "wine_glass", 24, 6.5, D, None, None, 1.5),
    (HALYARD, "Muscadet (bottle)", "beverage", "wine_bottle", 72, 20.0, BD, None, None, 2),
    (HALYARD, "Sancerre (bottle)", "beverage", "wine_bottle", 98, 28.0, BD, None, None, 3),
    (HALYARD, "Chablis 1er Cru (bottle)", "beverage", "wine_bottle", 135, 40.0, D, None, None, 2),
    (HALYARD, "Champagne (bottle)", "beverage", "wine_bottle", 160, 50.0, BD, None, None, 1.2),
    (HALYARD, "Meursault (bottle)", "beverage", "wine_bottle", 210, 65.0, D, None, None, 1),
    (HALYARD, "Halyard Martini", "beverage", "cocktail", 21, 4.0, D, None, None, 3),
    (HALYARD, "Bloody Mary", "beverage", "cocktail", 18, 3.5, B, None, None, 3),
    (HALYARD, "Gin & Tonic", "beverage", "cocktail", 19, 3.5, BD, None, None, 2),
    (HALYARD, "Bianco Spritz", "beverage", "cocktail", 18, 3.5, BD, None, None, 1.5),
    (HALYARD, "Pilsner", "beverage", "beer", 10, 2.5, BD, None, None, 1),
    (HALYARD, "Sparkling Water", "beverage", "non_alcoholic", 9, 1.0, BD, None, None, 2),
    (HALYARD, "Coffee", "beverage", "non_alcoholic", 7, 0.8, BD, None, None, 2),
    (HALYARD, "Zero-Proof Spritz", "beverage", "non_alcoholic", 14, 2.5, BD, None, None, 1),
    (HALYARD, "Private Dining Package (per guest)", "event", "private_event", 225, 70.0, D, None, None, 0),
    (SORREL, "Arancini", "food", "appetizer", 14, 3.0, LD, None, None, 3),
    (SORREL, "Burrata", "food", "appetizer", 18, 5.5, LD, None, None, 2.5),
    (SORREL, "Caesar Salad", "food", "appetizer", 15, 3.0, LD, None, None, 2),
    (SORREL, "Fritto Misto", "food", "appetizer", 19, 5.5, D, None, None, 1.5),
    (SORREL, "Cacio e Pepe", "food", "pasta", 22, 3.5, LD, None, CACIO_PRICE_CHANGE - timedelta(days=1), 4),
    (SORREL, "Cacio e Pepe", "food", "pasta", 24, 3.6, LD, CACIO_PRICE_CHANGE, None, 4),
    (SORREL, "Rigatoni alla Vodka", "food", "pasta", 24, 4.0, LD, None, None, 3),
    (SORREL, "Pappardelle Bolognese", "food", "pasta", 26, 5.5, LD, None, None, 2.5),
    (SORREL, "Spaghetti alle Vongole", "food", "pasta", 28, 7.5, D, None, None, 1.5),
    (SORREL, "Lasagna", "food", "pasta", 25, 5.0, LD, None, None, 1.5),
    (SORREL, "Margherita Pizza", "food", "pizza", 19, 3.5, LD, None, None, 2),
    (SORREL, "Diavola Pizza", "food", "pizza", 22, 4.5, LD, None, None, 1.5),
    (SORREL, "Chicken Milanese", "food", "entree", 32, 7.0, D, None, None, 2),
    (SORREL, "Whole Branzino", "food", "entree", 36, 11.0, D, None, None, 1.5),
    (SORREL, "Veal Chop", "food", "entree", 44, 15.0, D, None, None, 0.8),
    (SORREL, "Chicken Parm Hero", "food", "sandwich", 18, 4.5, L, None, None, 2),
    (SORREL, "Porchetta Sandwich", "food", "sandwich", 17, 4.5, L, None, None, 1.5),
    (SORREL, "Garlic Bread", "food", "side", 9, 1.5, LD, None, None, 2),
    (SORREL, "Broccoli Rabe", "food", "side", 10, 2.5, LD, None, None, 1),
    (SORREL, "Tiramisu", "food", "dessert", 12, 2.5, LD, None, None, 3),
    (SORREL, "Panna Cotta", "food", "dessert", 11, 2.0, LD, None, None, 1.5),
    (SORREL, "Affogato", "food", "dessert", 9, 1.8, LD, None, None, 1),
    (SORREL, "Pinot Grigio (glass)", "beverage", "wine_glass", 14, 3.5, LD, None, None, 2),
    (SORREL, "Montepulciano (glass)", "beverage", "wine_glass", 15, 3.8, LD, None, None, 2),
    (SORREL, "Chianti Classico (glass)", "beverage", "wine_glass", 16, 4.0, LD, None, None, 2),
    (SORREL, "Prosecco (glass)", "beverage", "wine_glass", 14, 3.5, LD, None, None, 1.5),
    (SORREL, "Montepulciano (bottle)", "beverage", "wine_bottle", 52, 15.0, LD, None, None, 2),
    (SORREL, "Chianti Classico (bottle)", "beverage", "wine_bottle", 62, 18.0, LD, None, None, 2),
    (SORREL, "Barbera (bottle)", "beverage", "wine_bottle", 68, 20.0, D, None, None, 1),
    (SORREL, "Barolo (bottle)", "beverage", "wine_bottle", 120, 38.0, D, None, None, 0.5),
    (SORREL, "Negroni", "beverage", "cocktail", 16, 3.0, LD, None, None, 3),
    (SORREL, "Aperol Spritz", "beverage", "cocktail", 15, 3.0, LD, None, None, 3),
    (SORREL, "Espresso Martini", "beverage", "cocktail", 17, 3.5, D, None, None, 2),
    (SORREL, "Peroni", "beverage", "beer", 9, 2.0, LD, None, None, 2),
    (SORREL, "San Pellegrino", "beverage", "non_alcoholic", 6, 1.0, LD, None, None, 2),
    (SORREL, "Espresso", "beverage", "non_alcoholic", 5, 0.5, LD, None, None, 2),
    (SORREL, "Italian Soda", "beverage", "non_alcoholic", 6, 1.0, L, None, None, 1),
]
MENU = []
for i, spec in enumerate(MENU_SPEC, start=1):
    loc, name, cat, sub, price, cost, periods, a_from, a_to, w = spec
    MENU.append(dict(item_id=i, location_id=loc, item_name=name, category=cat, subcategory=sub,
                     menu_price=float(price), unit_cost=cost, service_periods=periods,
                     active_from=a_from, active_to=a_to, weight=w))
ITEM = {m["item_id"]: m for m in MENU}


def item_named(loc, name, d):
    for m in MENU:
        if m["location_id"] == loc and m["item_name"] == name and is_active(m, d):
            return m
    raise KeyError(name)


def is_active(m, d):
    return (m["active_from"] is None or m["active_from"] <= d) and (m["active_to"] is None or d <= m["active_to"])


def pick(loc, d, period, subcats, tilt=0.0):
    """Weighted random menu item. tilt > 0 favors pricier items (used for upsell)."""
    pool = [m for m in MENU if m["location_id"] == loc and m["subcategory"] in subcats
            and period in m["service_periods"].split(",") and is_active(m, d) and m["weight"] > 0]
    weights = [m["weight"] * (m["menu_price"] / 50.0) ** tilt for m in pool]
    return rng.choices(pool, weights=weights, k=1)[0]


DRINK_MIX = {  # subcategory weights for a single drink
    (HALYARD, "dinner"): {"wine_glass": 0.40, "cocktail": 0.35, "beer": 0.07, "non_alcoholic": 0.18},
    (HALYARD, "brunch"): {"cocktail": 0.45, "wine_glass": 0.25, "non_alcoholic": 0.30},
    (SORREL, "dinner"): {"wine_glass": 0.40, "cocktail": 0.30, "beer": 0.15, "non_alcoholic": 0.15},
    (SORREL, "lunch"): {"non_alcoholic": 0.60, "wine_glass": 0.20, "beer": 0.10, "cocktail": 0.10},
}
# per-guest drink rate, chance the table orders a bottle instead (both scaled by upsell)
DRINK_RATE = {(HALYARD, "dinner"): (1.9, 0.45), (HALYARD, "brunch"): (1.3, 0.12),
              (SORREL, "dinner"): (1.5, 0.20), (SORREL, "lunch"): (0.8, 0.03)}


def pick_drink(loc, d, period, u):
    mix = DRINK_MIX[(loc, period)]
    sub = rng.choices(list(mix), weights=list(mix.values()), k=1)[0]
    return pick(loc, d, period, [sub], tilt=2.5 * (u - 1))


def build_order(loc, d, period, party, u, order_type):
    """Return {item_id: qty}. u = server upsell factor (~0.8-1.25)."""
    lines = defaultdict(int)

    def add(m, q=1):
        if q > 0:
            lines[m["item_id"]] += q

    if order_type == "bar":
        for _ in range(party):
            for _ in range(1 + poisson(0.9 * u)):
                add(pick_drink(loc, d, period, u))
        if rng.random() < 0.35 * u:
            add(pick(loc, d, period, ["appetizer"]))
        return lines

    thanksgiving = loc == HALYARD and d == THANKSGIVING
    if thanksgiving:
        add(item_named(HALYARD, "Thanksgiving Prix Fixe", d), party)
    elif loc == HALYARD and period == "dinner":
        for _ in range(party):
            if rng.random() < 0.97:
                add(pick(loc, d, period, ["entree"], tilt=1.5 * (u - 1)))
            if rng.random() < clamp(0.75 * u, 0, 0.95):
                add(pick(loc, d, period, ["appetizer"]))
            if rng.random() < 0.40 * u:
                add(pick(loc, d, period, ["dessert"]))
        for _ in range(poisson(party * 0.5 * u)):
            add(pick(loc, d, period, ["side"]))
    elif loc == HALYARD and period == "brunch":
        for _ in range(party):
            add(pick(loc, d, period, ["entree"]))
            if rng.random() < 0.30 * u:
                add(pick(loc, d, period, ["appetizer"]))
            if rng.random() < 0.12 * u:
                add(pick(loc, d, period, ["dessert"]))
    elif period == "dinner":  # Sorrel dinner
        for _ in range(party):
            main = rng.choices(["pasta", "pizza", "entree"], weights=[0.5, 0.2, 0.3], k=1)[0]
            add(pick(loc, d, period, [main], tilt=1.5 * (u - 1)))
            if rng.random() < 0.22 * u:
                add(pick(loc, d, period, ["dessert"]))
        for _ in range(poisson(party * 0.45 * u)):
            add(pick(loc, d, period, ["appetizer"]))
        for _ in range(poisson(party * 0.15 * u)):
            add(pick(loc, d, period, ["side"]))
    else:  # Sorrel lunch
        for _ in range(party):
            main = rng.choices(["sandwich", "pasta", "pizza"], weights=[0.35, 0.4, 0.25], k=1)[0]
            add(pick(loc, d, period, [main]))
            if rng.random() < 0.07 * u:
                add(pick(loc, d, period, ["dessert"]))
        for _ in range(poisson(party * 0.2 * u)):
            add(pick(loc, d, period, ["appetizer"]))

    drink_rate, bottle_p = DRINK_RATE[(loc, period)]
    if thanksgiving:
        bottle_p = 0.45
    if party >= 2 and rng.random() < clamp(bottle_p * u + 0.03 * (party - 2), 0, 0.9):
        add(pick(loc, d, period, ["wine_bottle"], tilt=3.0 * (u - 1)), max(1, round(party / 3.5)))
        extra = 0.6
    else:
        extra = drink_rate
    for _ in range(party):
        for _ in range(poisson(extra * u)):
            add(pick_drink(loc, d, period, u))
    return lines


# ----------------------------------------------------------------------------- employees

FIRST = ["Ava", "Marcus", "Priya", "Diego", "Hannah", "Kenji", "Sofia", "Malik", "Elena", "Tomas",
         "Grace", "Andre", "Nina", "Owen", "Leila", "Rafael", "Chloe", "Samir", "Maya", "Julian",
         "Zoe", "Victor", "Imani", "Lucas", "Rosa", "Theo", "Amara", "Felix", "Ines", "Caleb",
         "Yuki", "Dante", "Noor", "Isaac", "Carmen", "Gavin", "Lena", "Omar", "Talia", "Ezra",
         "Bianca", "Hugo", "Mira", "Jonah", "Alma", "Reza", "Paige", "Mateo", "Celeste", "Wes",
         "Lucia", "Darius", "Freya", "Nico", "Aisha", "Silas", "June", "Rohan", "Clara", "Abel",
         "Esme", "Kofi", "Greta", "Luis", "Anya", "Bruno", "Sana", "Milo", "Vera", "Idris",
         "Lola", "Arlo", "Rhea", "Cyrus", "Edie"]
LAST = ["Alvarez", "Brennan", "Castillo", "Dubois", "Eriksen", "Fontaine", "Garcia", "Hoffman",
        "Ibarra", "Jensen", "Kowalski", "Lindqvist", "Moreau", "Nakamura", "Okafor", "Petrov",
        "Quinn", "Rossi", "Santos", "Tanaka", "Ulrich", "Vasquez", "Whitfield", "Xu", "Yilmaz",
        "Zamora", "Abbott", "Bianchi", "Chen", "Delgado", "Esposito", "Ferreira", "Goldberg",
        "Haddad", "Iyer", "Juarez", "Kim", "Lombardi", "Mendez", "Novak", "Ortiz", "Park",
        "Ramos", "Silva", "Torres", "Vogel", "Walsh", "Young", "Ziegler", "Marino"]

# location -> [(role, department, pay_type, count, rate_or_salary_range, tipped)]
STAFF_PLAN = {
    HALYARD: [
        ("general_manager", "Management", "salary", 1, (128000, 140000), False),
        ("assistant_general_manager", "Management", "salary", 1, (86000, 94000), False),
        ("executive_chef", "Management", "salary", 1, (145000, 160000), False),
        ("sous_chef", "BOH", "salary", 1, (82000, 90000), False),
        ("server", "FOH", "hourly", 10, (TIPPED_CASH_WAGE, TIPPED_CASH_WAGE), True),
        ("bartender", "FOH", "hourly", 3, (TIPPED_CASH_WAGE, TIPPED_CASH_WAGE), True),
        ("host", "FOH", "hourly", 3, (18.50, 18.50), False),
        ("line_cook", "BOH", "hourly", 5, (22.00, 26.00), False),
        ("prep_cook", "BOH", "hourly", 2, (19.50, 19.50), False),
        ("dishwasher", "BOH", "hourly", 3, (17.50, 17.50), False),
    ],
    SORREL: [
        ("general_manager", "Management", "salary", 1, (98000, 106000), False),
        ("executive_chef", "Management", "salary", 1, (110000, 120000), False),
        ("sous_chef", "BOH", "salary", 1, (72000, 78000), False),
        ("server", "FOH", "hourly", 9, (TIPPED_CASH_WAGE, TIPPED_CASH_WAGE), True),
        ("bartender", "FOH", "hourly", 3, (TIPPED_CASH_WAGE, TIPPED_CASH_WAGE), True),
        ("host", "FOH", "hourly", 2, (18.00, 18.00), False),
        ("line_cook", "BOH", "hourly", 6, (21.00, 24.00), False),
        ("prep_cook", "BOH", "hourly", 2, (19.00, 19.00), False),
        ("dishwasher", "BOH", "hourly", 3, (17.25, 17.25), False),
    ],
}


def build_employees():
    names = [(f, l) for f in FIRST for l in LAST]
    rng.shuffle(names)
    used_first = set()
    emps = []

    def new(loc, role, dept, pay, value, tipped, hire, term=None):
        while True:
            f, l = names.pop()
            if f not in used_first:  # unique first names keep answers readable
                used_first.add(f)
                break
        e = dict(employee_id=len(emps) + 1, location_id=loc, first_name=f, last_name=l, role=role,
                 department=dept, pay_type=pay, is_tipped=tipped, hire_date=hire, termination_date=term,
                 hourly_rate=None, annual_salary=None, rates=[], upsell=None)
        if pay == "salary":
            e["annual_salary"] = float(round(value, -3))
        else:
            e["rates"] = [(date(2000, 1, 1), value)]
        if role in ("server", "bartender"):
            e["upsell"] = round(clamp(rng.gauss(1.0, 0.12), 0.78, 1.28), 3)
        emps.append(e)
        return e

    def hire_date(loc):
        span = (date(2026, 8, 1) - OPENED[loc]).days
        return OPENED[loc] + timedelta(days=rng.randrange(span))

    for loc, plan in STAFF_PLAN.items():
        for role, dept, pay, n, (lo, hi), tipped in plan:
            for _ in range(n):
                value = rng.uniform(lo, hi)
                value = round(value * 2) / 2 if pay == "hourly" and lo != hi else value
                new(loc, role, dept, pay, value, tipped, hire_date(loc))

    # Halyard's sixth line cook quit in August; the replacement starts 2026-11-02.
    new(HALYARD, "line_cook", "BOH", "hourly", 23.50, False, date(2024, 3, 11), date(2026, 8, 21))
    new(HALYARD, "line_cook", "BOH", "hourly", 23.00, False, LINE_COOK_HIRE)
    # Sorrel server turnover in October.
    leaving = [e for e in emps if e["location_id"] == SORREL and e["role"] == "server"][2]
    leaving["termination_date"] = date(2026, 10, 23)
    new(SORREL, "server", "FOH", "hourly", TIPPED_CASH_WAGE, True, date(2026, 10, 19))
    # Two Halyard line cooks get a $1.50 raise on 10/1, so dim_employee.hourly_rate
    # (current) differs from the rate on their September shifts.
    for e in [e for e in emps if e["location_id"] == HALYARD and e["role"] == "line_cook"
              and e["termination_date"] is None and e["hire_date"] < DATA_START][:2]:
        e["rates"].append((date(2026, 10, 1), e["rates"][-1][1] + 1.50))

    for e in emps:
        if e["rates"]:
            e["hourly_rate"] = e["rates"][-1][1]
    return emps


def rate_on(e, d):
    return [r for start, r in e["rates"] if start <= d][-1]


def is_employed(e, d):
    return e["hire_date"] <= d and (e["termination_date"] is None or d <= e["termination_date"])


# ----------------------------------------------------------------------------- staffing

SERVER_TARGET = {(HALYARD, "dinner"): 19, (HALYARD, "brunch"): 24,
                 (SORREL, "dinner"): 26, (SORREL, "lunch"): 30}

# (location, period, role) -> (clock-in hour, clock-out hour); hours > 24 = after midnight
SHIFT_TIMES = {
    (HALYARD, "dinner", "server"): (16.0, 23.25), (HALYARD, "dinner", "bartender"): (16.0, 23.75),
    (HALYARD, "dinner", "host"): (16.5, 22.5), (HALYARD, "dinner", "line_cook"): (14.0, 22.5),
    (HALYARD, "dinner", "dishwasher"): (16.0, 24.0),
    (HALYARD, "brunch", "server"): (9.5, 15.5), (HALYARD, "brunch", "bartender"): (10.0, 15.5),
    (HALYARD, "brunch", "host"): (10.0, 15.0), (HALYARD, "brunch", "line_cook"): (8.5, 15.0),
    (HALYARD, "brunch", "dishwasher"): (9.5, 15.5),
    (HALYARD, "prep", "prep_cook"): (8.0, 16.0),
    (SORREL, "dinner", "server"): (16.0, 23.5), (SORREL, "dinner", "bartender"): (16.0, 24.25),
    (SORREL, "dinner", "host"): (16.5, 22.5), (SORREL, "dinner", "line_cook"): (14.5, 23.0),
    (SORREL, "dinner", "dishwasher"): (16.5, 24.0),
    (SORREL, "lunch", "server"): (10.5, 15.5), (SORREL, "lunch", "bartender"): (11.0, 15.5),
    (SORREL, "lunch", "line_cook"): (9.5, 15.5), (SORREL, "lunch", "dishwasher"): (10.5, 15.5),
    (SORREL, "prep", "prep_cook"): (8.0, 15.5),
}


def staffing_needs(loc, d, period, forecast):
    """Hourly roles to schedule for one service, planned from the forecast."""
    busy = d.weekday() in (4, 5)
    if loc == HALYARD and period == "dinner" and d == BUYOUT_DATE:
        return {"server": 5, "bartender": 2, "host": 1, "line_cook": 4, "dishwasher": 2}
    dine = forecast * (1 - BAR_SHARE[(loc, period)])
    servers = max(2, round(dine / SERVER_TARGET[(loc, period)]))
    if loc == HALYARD and period == "dinner":
        return {"server": servers, "bartender": 3 if busy else 2, "host": 2 if busy else 1,
                "line_cook": 5 if busy or d == THANKSGIVING else 4, "dishwasher": 2}
    if loc == HALYARD:
        return {"server": servers, "bartender": 1, "host": 1, "line_cook": 2, "dishwasher": 1}
    if period == "dinner":
        return {"server": servers, "bartender": 2 if busy else 1, "host": 1,
                "line_cook": 4 if busy else 3, "dishwasher": 2 if busy else 1}
    return {"server": servers, "bartender": 1, "line_cook": 2, "dishwasher": 1}


class Scheduler:
    """Greedy weekly scheduler: fewest hours this week first, doubles only if needed."""

    def __init__(self, emps):
        self.emps = emps
        self.week_hours = defaultdict(float)  # (emp, week) -> planned hours
        self.week_shifts = defaultdict(int)
        self.day_end = {}  # (emp, date) -> latest planned clock-out today
        self.shifts = []

    def assign(self, loc, d, period, role, n):
        pool = [e for e in self.emps if e["location_id"] == loc and e["role"] == role
                and e["pay_type"] == "hourly" and is_employed(e, d)]
        wk = week_start(d)
        rng.shuffle(pool)
        pool.sort(key=lambda e: ((e["employee_id"], d) in self.day_end,
                                 self.week_shifts[(e["employee_id"], wk)] >= 5,
                                 self.week_hours[(e["employee_id"], wk)]))
        chosen = pool[:n]
        for e in chosen:
            self._add_shift(e, loc, d, period, role)
        return chosen

    def _add_shift(self, e, loc, d, period, role):
        start_h, end_h = SHIFT_TIMES[(loc, period, role)]
        if d == THANKSGIVING and period == "dinner":
            start_h, end_h = start_h - 3.5, end_h - 3.0
        if period == "dinner" and d.weekday() in (4, 5) and role in ("server", "bartender", "dishwasher"):
            end_h += 0.5
        clock_in = at(d, start_h) + timedelta(minutes=rng.randint(-10, 8))
        prior_end = self.day_end.get((e["employee_id"], d))
        if prior_end is not None:  # double: dinner starts when the earlier shift ends
            clock_in = max(clock_in, prior_end + timedelta(minutes=rng.randint(10, 25)))
        clock_out = at(d, end_h) + timedelta(minutes=rng.randint(-15, 25))
        span_h = (clock_out - clock_in).total_seconds() / 3600
        brk = 30 if span_h > 6 else 0
        hours = span_h - brk / 60
        wk = week_start(d)
        self.week_hours[(e["employee_id"], wk)] += hours
        self.week_shifts[(e["employee_id"], wk)] += 1
        self.day_end[(e["employee_id"], d)] = clock_out
        self.shifts.append(dict(employee=e, location_id=loc, business_date=d, role=role,
                                period=period, clock_in=clock_in, clock_out=clock_out,
                                break_minutes=brk, hourly_rate=rate_on(e, d)))


# ----------------------------------------------------------------------------- service simulation

PARTY_SIZES = [1, 2, 3, 4, 5, 6, 7, 8]
PARTY_WEIGHTS = [5, 45, 15, 22, 5, 5, 2, 1]
# seating window (start, peak, end hour) and mean duration (hours) per service
SEATING = {(HALYARD, "dinner"): (17.5, 19.5, 22.0, 2.1), (HALYARD, "brunch"): (11.0, 12.5, 14.25, 1.4),
           (SORREL, "dinner"): (17.0, 19.75, 22.75, 1.4), (SORREL, "lunch"): (11.5, 12.75, 14.75, 0.9)}
RESERVATION_RATE = {(HALYARD, "dinner"): 0.88, (HALYARD, "brunch"): 0.75,
                    (SORREL, "dinner"): 0.55, (SORREL, "lunch"): 0.30}
TABLES = {HALYARD: 32, SORREL: 22}


def split_parties(covers, sizes, weights):
    parties = []
    while covers > 0:
        p = min(rng.choices(sizes, weights=weights, k=1)[0], covers)
        parties.append(p)
        covers -= p
    return parties


def make_check(loc, d, period, order_type, party, server, opened, closed, lines, reservation=None):
    items = []
    for item_id, qty in sorted(lines.items()):
        price = ITEM[item_id]["menu_price"]
        gross = money(price * qty)
        comp_qty, reason = 0, None
        if order_type != "private_event" and rng.random() < 0.015:
            comp_qty = qty if rng.random() < 0.6 else 1
            if ITEM[item_id]["subcategory"] == "dessert" and rng.random() < 0.5:
                reason = "birthday"
            else:
                reason = rng.choices(["guest_recovery", "vip_courtesy", "kitchen_error"],
                                     weights=[0.4, 0.35 if loc == HALYARD else 0.15, 0.25], k=1)[0]
        comp = money(price * comp_qty)
        items.append(dict(item_id=item_id, quantity=qty, unit_price=price, gross_amount=gross,
                          comp_amount=comp, net_amount=money(gross - comp), comp_reason=reason))
    gross = money(sum(i["gross_amount"] for i in items))
    discount = money(sum(i["comp_amount"] for i in items))
    net = money(gross - discount)
    card_p = {"bar": 0.75, "dine_in": 0.95 if loc == HALYARD else 0.86, "private_event": 1.0}[order_type]
    payment = "card" if rng.random() < card_p else "cash"
    tip = 0.0
    if payment == "card":
        tip = money(net * (0.20 if order_type == "private_event" else clamp(rng.gauss(0.20, 0.025), 0.10, 0.30)))
    tax = money(net * TAX_RATE)
    return dict(location_id=loc, business_date=d, service_period=period, order_type=order_type,
                table_number=rng.randint(1, TABLES[loc]) if order_type == "dine_in" else None,
                server=server, guest_count=party, reservation=reservation, opened_at=opened,
                closed_at=closed, status="closed", payment_method=payment, gross_sales=gross,
                discount_amount=discount, net_sales=net, tax_amount=tax, tip_amount=tip,
                total_amount=money(net + tax + tip), items=items)


def new_reservation(loc, d, period, res_at, size, status, covers_seated, source=None, booked_at=None):
    if source is None:
        if loc == HALYARD:
            source = rng.choices(["online", "phone", "concierge"], weights=[0.70, 0.20, 0.10], k=1)[0]
        else:
            source = rng.choices(["online", "phone"], weights=[0.80, 0.20], k=1)[0]
    if booked_at is None:
        lead_days = rng.expovariate(1 / (10 if loc == HALYARD else 4))
        booked_at = res_at - timedelta(minutes=max(60, round(lead_days * 1440)))
    return dict(location_id=loc, reservation_date=d, reservation_at=res_at, service_period=period,
                party_size=size, status=status, source=source, booked_at=booked_at,
                covers_seated=covers_seated)


def simulate():
    emps = build_employees()
    sched = Scheduler(emps)
    checks, reservations = [], []
    service_load = {}  # (server_id, date, period) -> covers handled / target

    for d in dates():
        for loc in (HALYARD, SORREL):
            periods = service_periods(loc, d)
            if periods:
                sched.assign(loc, d, "prep", "prep_cook", 2 if (loc == HALYARD and d.weekday() in (4, 5)) else 1)
            for period in periods:
                fc = forecast_covers(loc, d, period)
                needs = staffing_needs(loc, d, period, fc)
                if rng.random() < 0.12 and needs["server"] > 2:
                    needs["server"] -= 1  # a server called out and the shift ran short
                staff = {role: sched.assign(loc, d, period, role, n) for role, n in needs.items()}

                if loc == HALYARD and period == "dinner" and d == BUYOUT_DATE:
                    checks.append(private_buyout(d, staff["server"][0], reservations))
                    continue

                actual = round(fc * math.exp(rng.gauss(0, 0.10)))
                bar_covers = round(actual * BAR_SHARE[(loc, period)])
                start, peak, end, dur = SEATING[(loc, period)]
                if d == THANKSGIVING:
                    start, peak, end, dur = 13.0, 16.0, 19.5, 2.3

                covers_by_server = defaultdict(int)
                for party in split_parties(actual - bar_covers, PARTY_SIZES, PARTY_WEIGHTS):
                    server = min(staff["server"], key=lambda e: (covers_by_server[e["employee_id"]], rng.random()))
                    covers_by_server[server["employee_id"]] += party
                    seat_h = rng.triangular(start, end, peak)
                    res = None
                    if rng.random() < (1.0 if d == THANKSGIVING else RESERVATION_RATE[(loc, period)]):
                        slot = at(d, math.floor(seat_h * 4) / 4)
                        booked = party if rng.random() > 0.06 else max(1, party + rng.choice([-1, 1]))
                        res = new_reservation(loc, d, period, slot, booked, "completed", party)
                        reservations.append(res)
                        opened = slot + timedelta(minutes=rng.randint(0, 20))
                    else:
                        opened = at(d, seat_h)
                    hours = max(0.6, rng.gauss(dur + 0.05 * (party - 2), 0.3))
                    closed = opened + timedelta(minutes=round(hours * 60))
                    lines = build_order(loc, d, period, party, server["upsell"], "dine_in")
                    checks.append(make_check(loc, d, period, "dine_in", party, server, opened, closed, lines, res))

                for party in split_parties(bar_covers, [1, 2], [0.6, 0.4]):
                    bartender = rng.choice(staff["bartender"])
                    opened = at(d, rng.uniform(start - 0.5, end + 0.75))
                    closed = opened + timedelta(minutes=round(max(0.3, rng.gauss(1.0, 0.35)) * 60))
                    lines = build_order(loc, d, period, party, bartender["upsell"], "bar")
                    checks.append(make_check(loc, d, period, "bar", party, bartender, opened, closed, lines))

                for sid, covers in covers_by_server.items():
                    service_load[(sid, d, period)] = covers / SERVER_TARGET[(loc, period)]

                # No-shows and cancellations: reservation rows with no check.
                n_completed = sum(1 for r in reservations if r["location_id"] == loc
                                  and r["reservation_date"] == d and r["service_period"] == period)
                for status, p in (("no_show", 0.04), ("cancelled", 0.09)):
                    for _ in range(sum(rng.random() < p for _ in range(n_completed))):
                        slot = at(d, math.floor(rng.triangular(start, end, peak) * 4) / 4)
                        size = rng.choices(PARTY_SIZES[:6], weights=PARTY_WEIGHTS[:6], k=1)[0]
                        reservations.append(new_reservation(loc, d, period, slot, size, status, 0))
    return emps, sched.shifts, checks, reservations, service_load


def private_buyout(d, server, reservations):
    res = new_reservation(HALYARD, d, "dinner", at(d, 18.5), BUYOUT_GUESTS, "completed", BUYOUT_GUESTS,
                          source="private_event", booked_at=datetime(2026, 8, 14, 11, 32))
    reservations.append(res)
    lines = defaultdict(int)
    for name, qty in [("Private Dining Package (per guest)", BUYOUT_GUESTS), ("Champagne (glass)", 60),
                      ("Sancerre (bottle)", 14), ("Chablis 1er Cru (bottle)", 10), ("Meursault (bottle)", 4),
                      ("Halyard Martini", 40), ("Sparkling Water", 30)]:
        lines[item_named(HALYARD, name, d)["item_id"]] += qty
    return make_check(HALYARD, d, "dinner", "private_event", BUYOUT_GUESTS, server,
                      at(d, 18.5) + timedelta(minutes=4), at(d, 23.3), lines, res)


# ----------------------------------------------------------------------------- surveys

COMMENTS = {
    "great": ["Wonderful evening, we'll be back.", "Every course was spot on.",
              "Our server made the night - great recommendations.", "Best meal we've had in months."],
    "ok": ["Good food, a bit loud.", "Nice night overall.", "Solid, if a little pricey.",
           "Food was good; dessert was the highlight."],
    "service": ["Our server was clearly stretched thin; long waits between courses.",
                "Waited 20 minutes for drinks.", "Had to flag someone down for the check.",
                "Service felt rushed and disorganized."],
    "food": ["Mains came out lukewarm.", "My fish was overcooked.", "Long wait for entrees."],
}


def build_surveys(checks, service_load):
    surveys = []
    for c in checks:
        if c["status"] != "closed" or c["reservation"] is None or rng.random() > 0.20:
            continue
        loc, d = c["location_id"], c["business_date"]
        load = service_load.get((c["server"]["employee_id"], d, c["service_period"]), 1.0)
        service_mu = clamp(4.55 - 1.6 * max(0.0, load - 1.0) + 0.25 * max(0.0, 1.0 - load), 1.5, 4.9)
        food_mu = 4.45 if loc == HALYARD else 4.30
        if loc == HALYARD and c["service_period"] == "dinner" and d.weekday() in (4, 5) and d < LINE_COOK_HIRE:
            food_mu -= 0.30  # short a line cook on the busiest nights
        amb_mu = 4.5 if loc == HALYARD else 4.2
        score = lambda mu, sd: int(clamp(round(rng.gauss(mu, sd)), 1, 5))
        service, food, amb = score(service_mu, 0.6), score(food_mu, 0.6), score(amb_mu, 0.5)
        overall = int(clamp(round(0.45 * food + 0.35 * service + 0.2 * amb + rng.gauss(0, 0.35)), 1, 5))
        ltr = None if rng.random() < 0.20 else int(clamp(round(2 * overall + rng.gauss(0, 1.0)), 0, 10))
        comment = None
        if rng.random() < 0.35:
            if service <= 2:
                comment = rng.choice(COMMENTS["service"])
            elif food <= 2:
                comment = rng.choice(COMMENTS["food"])
            else:
                comment = rng.choice(COMMENTS["great" if overall >= 5 else "ok"])
        submitted = c["closed_at"] + timedelta(minutes=round(60 * clamp(rng.lognormvariate(math.log(18), 0.8), 1, 120)))
        if submitted >= datetime.combine(AS_OF, time()):
            continue  # not received yet when the data was loaded
        row = dict(check=c, location_id=loc, visit_date=d, submitted_at=submitted, overall_score=overall,
                   food_score=food, service_score=service, ambiance_score=amb,
                   likelihood_to_recommend=ltr, comment=comment)
        surveys.append(row)
        # QUIRK: duplicate submissions, much likelier from unhappy guests.
        if rng.random() < (0.30 if overall <= 2 else 0.025):
            dup = dict(row, submitted_at=submitted + timedelta(minutes=rng.randint(1, 90)))
            if dup["submitted_at"] < datetime.combine(AS_OF, time()):
                surveys.append(dup)
    return surveys


# ----------------------------------------------------------------------------- quirks + finalization

def inject_check_quirks(checks):
    # QUIRK: voided checks kept with amounts. Mostly double-rung duplicates.
    voids = []
    for c in checks:
        if c["order_type"] != "private_event" and rng.random() < 0.006:
            voids.append(void_copy(c))
    # Make sure last Saturday has a large void, so excluding voids visibly matters.
    sat = max((c for c in checks if c["location_id"] == HALYARD and c["business_date"] == date(2026, 11, 28)),
              key=lambda c: c["net_sales"])
    voids.append(void_copy(sat))
    checks.extend(voids)
    # QUIRK: bartenders skip the guest-count prompt.
    for c in checks:
        if c["order_type"] == "bar" and rng.random() < 0.22:
            c["guest_count"] = None


def void_copy(c):
    v = dict(c, status="void", payment_method=None, tip_amount=0.0, reservation=None,
             items=[dict(i) for i in c["items"]])
    v["opened_at"] = c["opened_at"] + timedelta(minutes=rng.randint(1, 5))
    v["closed_at"] = v["opened_at"] + timedelta(minutes=rng.randint(2, 10))
    v["total_amount"] = money(v["net_sales"] + v["tax_amount"])
    return v


def finalize_shifts(shifts):
    # QUIRK: forgotten clock-outs. Random ~0.6% plus one guaranteed on 2026-11-28 at Halyard.
    forced = next(s for s in shifts if s["location_id"] == HALYARD and s["business_date"] == date(2026, 11, 28)
                  and s["role"] == "line_cook" and s["period"] == "dinner")
    for s in shifts:
        s["missing_out"] = s is forced or rng.random() < 0.006
    # Weekly overtime, Mon-Sun, allocated chronologically: hours past 40 are OT.
    shifts.sort(key=lambda s: (s["employee"]["employee_id"], s["clock_in"]))
    cum = defaultdict(float)
    for s in shifts:
        if s["missing_out"]:
            s.update(clock_out=None, hours_worked=None, regular_hours=None, overtime_hours=None, labor_cost=None)
            continue  # payroll hasn't fixed it, so it doesn't count toward the week yet
        hours = round((s["clock_out"] - s["clock_in"]).total_seconds() / 3600 - s["break_minutes"] / 60, 2)
        key = (s["employee"]["employee_id"], week_start(s["business_date"]))
        regular = round(max(0.0, min(hours, 40.0 - cum[key])), 2)
        overtime = round(hours - regular, 2)
        cum[key] += hours
        s.update(hours_worked=hours, regular_hours=regular, overtime_hours=overtime,
                 labor_cost=money(regular * s["hourly_rate"] + overtime * s["hourly_rate"] * 1.5))
    shifts.sort(key=lambda s: (s["business_date"], s["location_id"], s["clock_in"], s["employee"]["employee_id"]))


def to_rows(emps, shifts, checks, reservations, surveys):
    reservations.sort(key=lambda r: (r["reservation_at"], r["location_id"], r["booked_at"]))
    for i, r in enumerate(reservations, 1):
        r["reservation_id"] = i
    checks.sort(key=lambda c: (c["opened_at"], c["location_id"], c["status"]))
    for i, c in enumerate(checks, 1):
        c["check_id"] = i
    surveys.sort(key=lambda s: s["submitted_at"])

    t = {}
    t["dataset_info"] = [(AS_OF, DATA_START, DATA_END, "America/New_York", "USD", TAX_RATE, SEED)]
    t["dim_location"] = [row for row in LOCATIONS]
    t["dim_employee"] = [(e["employee_id"], e["location_id"], e["first_name"], e["last_name"], e["role"],
                          e["department"], e["pay_type"], e["hourly_rate"], e["annual_salary"], e["is_tipped"],
                          e["hire_date"], e["termination_date"]) for e in emps]
    t["dim_menu_item"] = [(m["item_id"], m["location_id"], m["item_name"], m["category"], m["subcategory"],
                           m["menu_price"], m["unit_cost"], m["service_periods"], m["active_from"], m["active_to"])
                          for m in MENU]
    t["fct_reservation"] = [(r["reservation_id"], r["location_id"], r["reservation_date"], r["reservation_at"],
                             r["service_period"], r["party_size"], r["status"], r["source"], r["booked_at"],
                             r["covers_seated"]) for r in reservations]
    t["fct_check"] = [(c["check_id"], c["location_id"], c["business_date"], c["service_period"], c["order_type"],
                       c["table_number"], c["server"]["employee_id"], c["guest_count"],
                       c["reservation"]["reservation_id"] if c["reservation"] else None,
                       c["opened_at"], c["closed_at"], c["status"], c["payment_method"], c["gross_sales"],
                       c["discount_amount"], c["net_sales"], c["tax_amount"], c["tip_amount"], c["total_amount"])
                      for c in checks]
    items, n = [], 0
    for c in checks:
        for i in c["items"]:
            n += 1
            items.append((n, c["check_id"], c["location_id"], c["business_date"], i["item_id"], i["quantity"],
                          i["unit_price"], i["gross_amount"], i["comp_amount"], i["net_amount"], i["comp_reason"]))
    t["fct_check_item"] = items
    t["fct_labor_shift"] = [(i, s["employee"]["employee_id"], s["location_id"], s["business_date"], s["role"],
                             s["clock_in"], s["clock_out"], s["break_minutes"], s["hours_worked"],
                             s["regular_hours"], s["overtime_hours"], s["hourly_rate"], s["labor_cost"])
                            for i, s in enumerate(shifts, 1)]
    t["fct_guest_survey"] = [(i, s["location_id"], s["check"]["check_id"], s["visit_date"], s["submitted_at"],
                              s["overall_score"], s["food_score"], s["service_score"], s["ambiance_score"],
                              s["likelihood_to_recommend"], s["comment"]) for i, s in enumerate(surveys, 1)]
    return t


LOAD_ORDER = ["dataset_info", "dim_location", "dim_employee", "dim_menu_item", "fct_reservation",
              "fct_check", "fct_check_item", "fct_labor_shift", "fct_guest_survey"]


def write_db(tables):
    tmp_db = DB_PATH.with_suffix(".duckdb.tmp")
    tmp_db.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp_db))
    con.execute(SCHEMA_PATH.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        for name in LOAD_ORDER:
            path = Path(tmp) / f"{name}.csv"
            with path.open("w", newline="") as f:
                csv.writer(f).writerows(
                    [["" if v is None else ("true" if v is True else "false" if v is False else v) for v in row]
                     for row in tables[name]])
            con.execute(f"COPY {name} FROM '{path}' (HEADER false, NULLSTR '')")
    con.close()
    tmp_db.replace(DB_PATH)


# ----------------------------------------------------------------------------- sanity report

QUIRK_CHECKS = [
    ("voided checks (kept with amounts)",
     "SELECT count(*), sum(net_sales) FROM fct_check WHERE status = 'void'"),
    ("  ...incl. Halyard 2026-11-28",
     "SELECT count(*), sum(net_sales) FROM fct_check WHERE status = 'void' AND location_id = 1 AND business_date = '2026-11-28'"),
    ("bar checks with NULL guest_count",
     "SELECT count(*), sum(net_sales) FROM fct_check WHERE guest_count IS NULL"),
    ("forgotten clock-outs",
     "SELECT count(*), count(*) FILTER (WHERE business_date = '2026-11-28') FROM fct_labor_shift WHERE clock_out IS NULL"),
    ("duplicate survey submissions (extra rows)",
     "SELECT count(*) - count(DISTINCT check_id), NULL FROM fct_guest_survey"),
    ("Cacio e Pepe item_ids",
     "SELECT string_agg(item_id::VARCHAR || ' @ $' || menu_price::VARCHAR, ', '), NULL FROM dim_menu_item WHERE item_name = 'Cacio e Pepe'"),
    ("checks closing after midnight",
     "SELECT count(*), NULL FROM fct_check WHERE closed_at::DATE > business_date"),
    ("cash checks (tip recorded as 0)",
     "SELECT count(*), sum(tip_amount) FROM fct_check WHERE payment_method = 'cash'"),
    ("private buyout check",
     "SELECT guest_count, net_sales FROM fct_check WHERE order_type = 'private_event'"),
]

SUMMARY = """
SELECT l.location_name, strftime(c.business_date, '%Y-%m') AS month,
       count(*) AS checks, sum(c.guest_count) AS covers, round(sum(c.net_sales)) AS net_sales,
       round(sum(c.net_sales) / sum(c.guest_count), 2) AS avg_check_naive
FROM fct_check c JOIN dim_location l USING (location_id)
WHERE c.status <> 'void'
GROUP BY ALL ORDER BY 1, 2
"""

LABOR = """
WITH s AS (SELECT location_id, sum(net_sales) AS sales FROM fct_check WHERE status <> 'void' GROUP BY 1),
     lab AS (SELECT location_id, sum(labor_cost) AS labor, sum(overtime_hours) AS ot FROM fct_labor_shift GROUP BY 1)
SELECT l.location_name, round(lab.labor) AS hourly_labor, round(100 * lab.labor / s.sales, 1) AS labor_pct,
       round(lab.ot) AS overtime_hours
FROM s JOIN lab USING (location_id) JOIN dim_location l USING (location_id) ORDER BY 1
"""

LINE_COOK_OT = """
SELECT CASE WHEN business_date < DATE '2026-11-02' THEN 'before 11/2 hire' ELSE 'after 11/2 hire' END AS period,
       round(sum(overtime_hours) / count(DISTINCT date_trunc('week', business_date)), 1) AS ot_hours_per_week
FROM fct_labor_shift WHERE location_id = 1 AND role = 'line_cook' GROUP BY 1 ORDER BY 1 DESC
"""

LOAD_VS_SCORE = """
WITH shift_covers AS (
  SELECT server_id, business_date, service_period, sum(guest_count) AS covers
  FROM fct_check WHERE status <> 'void' AND order_type = 'dine_in' GROUP BY ALL),
s AS (SELECT * FROM fct_guest_survey QUALIFY row_number() OVER (PARTITION BY check_id ORDER BY submitted_at) = 1)
SELECT c.location_id, CASE WHEN sc.covers < 18 THEN 'a: <18' WHEN sc.covers < 24 THEN 'b: 18-23'
                           WHEN sc.covers < 30 THEN 'c: 24-29' ELSE 'd: 30+' END AS covers_per_server,
       count(*) AS responses, round(avg(s.service_score), 2) AS avg_service
FROM s JOIN fct_check c USING (check_id)
JOIN shift_covers sc ON sc.server_id = c.server_id AND sc.business_date = c.business_date
                     AND sc.service_period = c.service_period
GROUP BY ALL ORDER BY 1, 2
"""


def report():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    print(f"Built {DB_PATH.relative_to(HERE.parent)}\n")
    for (t,) in con.execute("SELECT table_name FROM duckdb_tables() ORDER BY table_name").fetchall():
        print(f"  {t:<18} {con.execute(f'SELECT count(*) FROM {t}').fetchall()[0][0]:>8,} rows")
    print("\nQuirk inventory (every documented quirk must be present):")
    for label, sql in QUIRK_CHECKS:
        a, b = con.execute(sql).fetchall()[0]
        assert a not in (None, 0, ""), f"quirk missing: {label}"
        print(f"  {label:<44} {a}" + ("" if b is None else f"  ({b})"))
    for title, sql in [("Monthly sales (non-void)", SUMMARY), ("Hourly labor vs sales", LABOR),
                       ("Halyard line-cook overtime", LINE_COOK_OT),
                       ("Server load vs service score (deduped surveys)", LOAD_VS_SCORE)]:
        print(f"\n{title}:")
        rel = con.sql(sql)
        print(rel)
    con.close()


def main():
    emps, shifts, checks, reservations, service_load = simulate()
    inject_check_quirks(checks)
    surveys = build_surveys(checks, service_load)
    finalize_shifts(shifts)
    write_db(to_rows(emps, shifts, checks, reservations, surveys))
    report()


if __name__ == "__main__":
    sys.exit(main())
