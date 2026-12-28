CREATE TABLE IF NOT EXISTS station_live_observations (
  station_id TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  fetched_at TEXT NOT NULL,
  aqi REAL,
  pm25 REAL,
  pm10 REAL,
  prominent TEXT,
  source TEXT NOT NULL,
  PRIMARY KEY (station_id, observed_at)
);
CREATE INDEX IF NOT EXISTS idx_station_live_observations_time ON station_live_observations (observed_at);
CREATE INDEX IF NOT EXISTS idx_station_live_observations_station_time ON station_live_observations (station_id, observed_at DESC);
