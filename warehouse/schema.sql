-- Mock restaurant warehouse (DuckDB).
--
-- Written to stay close to what this would look like in Redshift: a star schema
-- (dim_* / fct_*), DATE / TIMESTAMP / DECIMAL types, and keys that document the
-- joins. The "Redshift:" notes show the distribution and sort keys each table
-- would get there.
--
-- The COMMENT ON statements matter: they are stored in the database catalog, and
-- the agent's describe_table tool reads them. The documentation travels with the
-- schema, the way dbt docs or Redshift table comments would in production.

CREATE TABLE dataset_info (
    as_of_date        DATE         NOT NULL,
    data_start_date   DATE         NOT NULL,
    data_end_date     DATE         NOT NULL,
    timezone          VARCHAR      NOT NULL,
    currency          VARCHAR      NOT NULL,
    sales_tax_rate    DECIMAL(6,5) NOT NULL,
    generator_seed    INTEGER      NOT NULL
);
COMMENT ON TABLE dataset_info IS 'Single row describing this dataset. as_of_date is "today": resolve relative dates (last Saturday, last week, this month) against it, not the system clock. Data is loaded through data_end_date (the night before as_of_date).';

-- Redshift: DISTSTYLE ALL (small dimension, copied to every node)
CREATE TABLE dim_location (
    location_id       INTEGER PRIMARY KEY,
    location_name     VARCHAR NOT NULL,
    concept           VARCHAR NOT NULL,
    neighborhood      VARCHAR NOT NULL,
    city              VARCHAR NOT NULL,
    seats             INTEGER NOT NULL,
    opened_on         DATE    NOT NULL,
    operating_pattern VARCHAR NOT NULL
);
COMMENT ON TABLE dim_location IS 'One row per restaurant.';
COMMENT ON COLUMN dim_location.operating_pattern IS 'Regular service days and periods. Days not listed are closed, so missing dates in fact tables are expected, not data gaps.';
COMMENT ON COLUMN dim_location.seats IS 'Total seats: dining-room tables (dim_dining_table) plus bar seats.';

-- Redshift: DISTSTYLE ALL
CREATE TABLE dim_dining_table (
    location_id       INTEGER NOT NULL REFERENCES dim_location(location_id),
    table_number      INTEGER NOT NULL,
    seats             INTEGER NOT NULL,
    PRIMARY KEY (location_id, table_number)
);
COMMENT ON TABLE dim_dining_table IS 'Dining-room tables at each restaurant (bar seats are not tables). Join fct_check on (location_id, table_number). A table seats one party at a time.';

-- Redshift: DISTSTYLE ALL
CREATE TABLE dim_employee (
    employee_id       INTEGER PRIMARY KEY,
    location_id       INTEGER NOT NULL REFERENCES dim_location(location_id),
    first_name        VARCHAR NOT NULL,
    last_name         VARCHAR NOT NULL,
    role              VARCHAR NOT NULL,
    department        VARCHAR NOT NULL,
    pay_type          VARCHAR NOT NULL,
    hourly_rate       DECIMAL(8,2),
    annual_salary     DECIMAL(10,2),
    is_tipped         BOOLEAN NOT NULL,
    hire_date         DATE    NOT NULL,
    termination_date  DATE
);
COMMENT ON TABLE dim_employee IS 'All staff, current and former. Salaried managers appear here but have no rows in fct_labor_shift.';
COMMENT ON COLUMN dim_employee.role IS 'server | bartender | host | line_cook | prep_cook | dishwasher | sous_chef | general_manager | assistant_general_manager | executive_chef';
COMMENT ON COLUMN dim_employee.department IS 'FOH (front of house) | BOH (back of house) | Management';
COMMENT ON COLUMN dim_employee.pay_type IS 'hourly | salary. hourly_rate is NULL for salaried staff; annual_salary is NULL for hourly staff.';
COMMENT ON COLUMN dim_employee.hourly_rate IS 'Current base rate. Tipped roles (server, bartender) are paid a tipped cash wage. Use fct_labor_shift.hourly_rate for the rate actually paid on a shift.';
COMMENT ON COLUMN dim_employee.termination_date IS 'NULL if still employed.';

-- Redshift: DISTSTYLE ALL while small; DISTKEY(guest_id) once the guest list grows large
CREATE TABLE dim_guest (
    guest_id            INTEGER PRIMARY KEY,
    first_name          VARCHAR NOT NULL,
    last_name           VARCHAR NOT NULL,
    profile_created_on  DATE    NOT NULL
);
COMMENT ON TABLE dim_guest IS 'Guest profiles from the reservation system, one per person, shared by both restaurants. Includes every guest with at least one reservation in the data window. Guests are only known when they book: walk-in and bar guests have no profile, and only the person who booked is identified, not the rest of the party. Names are not unique (two different guests can share a name), so count and group guests by guest_id.';
COMMENT ON COLUMN dim_guest.profile_created_on IS 'Date the guest first booked with the group. Can be years before data_start_date, but visits before data_start_date are not in this warehouse.';

-- Redshift: DISTSTYLE ALL
CREATE TABLE dim_menu_item (
    item_id           INTEGER PRIMARY KEY,
    location_id       INTEGER NOT NULL REFERENCES dim_location(location_id),
    item_name         VARCHAR NOT NULL,
    category          VARCHAR NOT NULL,
    subcategory       VARCHAR NOT NULL,
    menu_price        DECIMAL(8,2) NOT NULL,
    unit_cost         DECIMAL(8,2) NOT NULL,
    service_periods   VARCHAR NOT NULL,
    active_from       DATE,
    active_to         DATE
);
COMMENT ON TABLE dim_menu_item IS 'Menu items by location. A price change creates a new item_id with the same item_name, so count or sum dishes by item_name (and location), not item_id.';
COMMENT ON COLUMN dim_menu_item.category IS 'food | beverage | event';
COMMENT ON COLUMN dim_menu_item.subcategory IS 'food: appetizer, entree, pasta, pizza, sandwich, side, dessert, prix_fixe. beverage: wine_glass, wine_bottle, cocktail, beer, non_alcoholic. event: private_event.';
COMMENT ON COLUMN dim_menu_item.unit_cost IS 'Recipe cost per serving as of today (ingredients / product only). Costs change when supplier prices change, so for food cost or profit over a past period use the cost in effect on each business date from dim_recipe_cost.';
COMMENT ON COLUMN dim_menu_item.service_periods IS 'Comma-separated service periods the item is offered in, e.g. "brunch,dinner".';
COMMENT ON COLUMN dim_menu_item.active_from IS 'First date on the menu; NULL means before the dataset starts.';
COMMENT ON COLUMN dim_menu_item.active_to IS 'Last date on the menu; NULL means still active.';

-- Redshift: DISTSTYLE ALL
CREATE TABLE dim_recipe_cost (
    item_id           INTEGER NOT NULL REFERENCES dim_menu_item(item_id),
    effective_from    DATE NOT NULL,
    effective_to      DATE,
    unit_cost         DECIMAL(8,2) NOT NULL,
    PRIMARY KEY (item_id, effective_from)
);
COMMENT ON TABLE dim_recipe_cost IS 'History of each menu item''s recipe cost per serving (from the costing system, updated when supplier prices change). One row per item per cost period; the periods for an item don''t overlap. Join on item_id with business_date BETWEEN effective_from AND coalesce(effective_to, DATE ''9999-12-31''). This is theoretical cost (recipe x current ingredient prices); actual food cost from purchases and inventory counts is not in this warehouse.';
COMMENT ON COLUMN dim_recipe_cost.effective_from IS 'First business date this cost applies. History starts with the dataset, so the earliest row for an item may begin on the first data date.';
COMMENT ON COLUMN dim_recipe_cost.effective_to IS 'Last business date this cost applies; NULL means it is the current cost (equal to dim_menu_item.unit_cost).';

-- Redshift: DISTKEY(location_id) SORTKEY(reservation_date)
CREATE TABLE fct_reservation (
    reservation_id    INTEGER PRIMARY KEY,
    location_id       INTEGER   NOT NULL REFERENCES dim_location(location_id),
    guest_id          INTEGER   NOT NULL REFERENCES dim_guest(guest_id),
    reservation_date  DATE      NOT NULL,
    reservation_at    TIMESTAMP NOT NULL,
    service_period    VARCHAR   NOT NULL,
    party_size        INTEGER   NOT NULL,
    status            VARCHAR   NOT NULL,
    source            VARCHAR   NOT NULL,
    booked_at         TIMESTAMP NOT NULL,
    covers_seated     INTEGER   NOT NULL
);
COMMENT ON TABLE fct_reservation IS 'Reservations, including no-shows and cancellations. Walk-in guests have no reservation row; use fct_check.guest_count for covers actually served. Requests that could not be booked (no table free) and walk-ins who left without being seated are not recorded anywhere.';
COMMENT ON COLUMN fct_reservation.guest_id IS 'Guest who made the booking. Join to dim_guest.';
COMMENT ON COLUMN fct_reservation.reservation_at IS 'Booked arrival time. Guests may arrive a few minutes late; the actual seating time is fct_check.opened_at.';
COMMENT ON COLUMN fct_reservation.party_size IS 'Party size as booked. Can differ from covers_seated when the party arrives short or with extra guests.';
COMMENT ON COLUMN fct_reservation.status IS 'completed | no_show | cancelled';
COMMENT ON COLUMN fct_reservation.source IS 'online | phone | concierge | private_event';
COMMENT ON COLUMN fct_reservation.covers_seated IS 'Guests actually seated. 0 unless status = completed.';

-- Redshift: DISTKEY(check_id) SORTKEY(business_date) -- co-located with fct_check_item for the join
CREATE TABLE fct_check (
    check_id          INTEGER PRIMARY KEY,
    location_id       INTEGER   NOT NULL REFERENCES dim_location(location_id),
    business_date     DATE      NOT NULL,
    service_period    VARCHAR   NOT NULL,
    order_type        VARCHAR   NOT NULL,
    table_number      INTEGER,
    server_id         INTEGER   NOT NULL REFERENCES dim_employee(employee_id),
    guest_count       INTEGER,
    reservation_id    INTEGER REFERENCES fct_reservation(reservation_id),
    guest_id          INTEGER REFERENCES dim_guest(guest_id),
    opened_at         TIMESTAMP NOT NULL,
    closed_at         TIMESTAMP NOT NULL,
    status            VARCHAR   NOT NULL,
    payment_method    VARCHAR,
    gross_sales       DECIMAL(10,2) NOT NULL,
    discount_amount   DECIMAL(10,2) NOT NULL,
    net_sales         DECIMAL(10,2) NOT NULL,
    tax_amount        DECIMAL(10,2) NOT NULL,
    tip_amount        DECIMAL(10,2) NOT NULL,
    total_amount      DECIMAL(10,2) NOT NULL
);
COMMENT ON TABLE fct_check IS 'One row per guest check from the POS. Voided checks are kept with their amounts. Exclude status = ''void'' from every sales, covers and check-count metric.';
COMMENT ON COLUMN fct_check.business_date IS 'The service day the check belongs to. A dinner check that closes after midnight still belongs to the previous business_date.';
COMMENT ON COLUMN fct_check.service_period IS 'lunch | brunch | dinner';
COMMENT ON COLUMN fct_check.order_type IS 'dine_in | bar | private_event';
COMMENT ON COLUMN fct_check.server_id IS 'Employee who owned the check (a server, or a bartender for bar checks). Join to dim_employee.employee_id.';
COMMENT ON COLUMN fct_check.guest_count IS 'Covers on the check. Sometimes NULL on bar checks when the bartender skipped the guest-count prompt.';
COMMENT ON COLUMN fct_check.table_number IS 'Dining-room table; join dim_dining_table on (location_id, table_number). NULL for bar and private-event checks.';
COMMENT ON COLUMN fct_check.reservation_id IS 'NULL for walk-ins and bar guests.';
COMMENT ON COLUMN fct_check.guest_id IS 'Guest who booked, copied from the reservation. NULL for walk-ins, bar checks and voided checks: those guests are not identified.';
COMMENT ON COLUMN fct_check.opened_at IS 'When the check was opened. For dine-in checks this is when the party was seated.';
COMMENT ON COLUMN fct_check.closed_at IS 'When the check was paid. Guests may stay a while after paying and the table is then cleared and reset; neither is recorded, so the time from closed_at to the next opened_at on the same table includes lingering, bussing and time the table sat free.';
COMMENT ON COLUMN fct_check.status IS 'closed | void';
COMMENT ON COLUMN fct_check.payment_method IS 'card | cash. NULL on voided checks.';
COMMENT ON COLUMN fct_check.gross_sales IS 'Sum of item prices before comps and discounts, excluding tax and tip.';
COMMENT ON COLUMN fct_check.net_sales IS 'gross_sales - discount_amount. This is "sales" for all reporting (excludes tax and tip).';
COMMENT ON COLUMN fct_check.tip_amount IS 'Card tips only. Cash tips are not recorded in the POS, so cash checks show 0.';

-- Redshift: DISTKEY(check_id) SORTKEY(business_date)
CREATE TABLE fct_check_item (
    check_item_id     INTEGER PRIMARY KEY,
    check_id          INTEGER NOT NULL REFERENCES fct_check(check_id),
    location_id       INTEGER NOT NULL,
    business_date     DATE    NOT NULL,
    item_id           INTEGER NOT NULL REFERENCES dim_menu_item(item_id),
    quantity          INTEGER NOT NULL,
    unit_price        DECIMAL(8,2)  NOT NULL,
    gross_amount      DECIMAL(10,2) NOT NULL,
    comp_amount       DECIMAL(10,2) NOT NULL,
    net_amount        DECIMAL(10,2) NOT NULL,
    comp_reason       VARCHAR
);
COMMENT ON TABLE fct_check_item IS 'Line items on each check. location_id and business_date are copied from fct_check for convenience; still join to fct_check to exclude voided checks.';
COMMENT ON COLUMN fct_check_item.unit_price IS 'Price charged at the time of sale.';
COMMENT ON COLUMN fct_check_item.comp_amount IS 'Value given away (comped) on this line. 0 if not comped.';
COMMENT ON COLUMN fct_check_item.net_amount IS 'gross_amount - comp_amount.';
COMMENT ON COLUMN fct_check_item.comp_reason IS 'guest_recovery | vip_courtesy | kitchen_error | birthday. NULL if not comped.';

-- Redshift: DISTKEY(employee_id) SORTKEY(business_date)
CREATE TABLE fct_labor_shift (
    shift_id          INTEGER PRIMARY KEY,
    employee_id       INTEGER   NOT NULL REFERENCES dim_employee(employee_id),
    location_id       INTEGER   NOT NULL REFERENCES dim_location(location_id),
    business_date     DATE      NOT NULL,
    role              VARCHAR   NOT NULL,
    clock_in          TIMESTAMP NOT NULL,
    clock_out         TIMESTAMP,
    break_minutes     INTEGER   NOT NULL,
    hours_worked      DECIMAL(6,2),
    regular_hours     DECIMAL(6,2),
    overtime_hours    DECIMAL(6,2),
    hourly_rate       DECIMAL(8,2) NOT NULL,
    labor_cost        DECIMAL(10,2)
);
COMMENT ON TABLE fct_labor_shift IS 'Hourly staff time punches. Salaried managers are not included. labor_cost is wages only (no payroll taxes, benefits or tips).';
COMMENT ON COLUMN fct_labor_shift.clock_out IS 'NULL when the employee forgot to clock out and payroll has not corrected it yet. hours_worked, regular_hours, overtime_hours and labor_cost are also NULL on those rows.';
COMMENT ON COLUMN fct_labor_shift.break_minutes IS 'Unpaid meal break, already subtracted from hours_worked.';
COMMENT ON COLUMN fct_labor_shift.overtime_hours IS 'Hours beyond 40 in the Monday-Sunday workweek, paid at 1.5x hourly_rate.';
COMMENT ON COLUMN fct_labor_shift.hourly_rate IS 'Rate paid on this shift.';
COMMENT ON COLUMN fct_labor_shift.labor_cost IS 'regular_hours * hourly_rate + overtime_hours * hourly_rate * 1.5.';

-- Redshift: DISTKEY(location_id) SORTKEY(visit_date)
CREATE TABLE fct_guest_survey (
    response_id              INTEGER PRIMARY KEY,
    location_id              INTEGER   NOT NULL REFERENCES dim_location(location_id),
    check_id                 INTEGER   NOT NULL REFERENCES fct_check(check_id),
    visit_date               DATE      NOT NULL,
    submitted_at             TIMESTAMP NOT NULL,
    overall_score            SMALLINT  NOT NULL,
    food_score               SMALLINT  NOT NULL,
    service_score            SMALLINT  NOT NULL,
    ambiance_score           SMALLINT  NOT NULL,
    likelihood_to_recommend  SMALLINT,
    comment                  VARCHAR
);
COMMENT ON TABLE fct_guest_survey IS 'Post-visit guest surveys, sent to guests who booked a reservation. Scores are 1-5. Some guests submit the same survey twice: deduplicate on check_id (keep the earliest submitted_at) before averaging.';
COMMENT ON COLUMN fct_guest_survey.check_id IS 'The check for the visit. Join to fct_check to get the server.';
COMMENT ON COLUMN fct_guest_survey.likelihood_to_recommend IS '0-10 Net Promoter question; optional, so sometimes NULL. NPS = % of responses scoring 9-10 minus % scoring 0-6.';
