CREATE TABLE IF NOT EXISTS readings (
    timestamp_utc TEXT PRIMARY KEY,
    demand_mw DOUBLE PRECISION NOT NULL CHECK (demand_mw > 0),
    price DOUBLE PRECISION NOT NULL,
    temperature_c DOUBLE PRECISION NOT NULL,
    wind_mw DOUBLE PRECISION NOT NULL CHECK (wind_mw >= 0)
);
CREATE TABLE IF NOT EXISTS snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    predictions TEXT NOT NULL,
    metadata TEXT NOT NULL
);
