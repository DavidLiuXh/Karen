"""SQLite state shared by all Karen instances using the same memory directory."""

import json
from uuid import uuid4

SUBSCRIPTION_INTERVAL = 6 * 3600
MAX_ACTIVE_SUBSCRIPTIONS = 5


class DiscoveryStore:
    def __init__(self, storage):
        self.storage = storage
        with storage.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS discovery_settings (
                    key TEXT PRIMARY KEY, value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS discovery_subscriptions (
                    id TEXT PRIMARY KEY, topic_key TEXT NOT NULL UNIQUE, topic TEXT NOT NULL,
                    criteria TEXT NOT NULL, enabled INTEGER NOT NULL, next_due REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS discovery_work (
                    id TEXT PRIMARY KEY, stage TEXT NOT NULL, due REAL NOT NULL,
                    expires REAL NOT NULL, data TEXT NOT NULL DEFAULT '{}',
                    attempts INTEGER NOT NULL DEFAULT 0, lease TEXT
                );
                CREATE INDEX IF NOT EXISTS discovery_due ON discovery_work(stage, due);
                CREATE TABLE IF NOT EXISTS discovery_events (
                    key TEXT PRIMARY KEY, work_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS discovery_delivery_days (
                    day TEXT NOT NULL, work_id TEXT NOT NULL, PRIMARY KEY(day, work_id)
                );
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = db.execute("PRAGMA table_info(discovery_delivery_days)").fetchall()
            if not any(column["name"] == "work_id" and column["pk"] for column in columns):
                db.execute("ALTER TABLE discovery_delivery_days RENAME TO discovery_delivery_days_previous")
                db.execute("CREATE TABLE discovery_delivery_days ("
                           "day TEXT NOT NULL, work_id TEXT NOT NULL, PRIMARY KEY(day, work_id))")
                db.execute("INSERT INTO discovery_delivery_days SELECT day, work_id "
                           "FROM discovery_delivery_days_previous")
                db.execute("DROP TABLE discovery_delivery_days_previous")

    def settings(self):
        with self.storage.connection() as db:
            return {row["key"]: row["value"] for row in db.execute("SELECT * FROM discovery_settings")}

    def setting(self, key, value):
        with self.storage.connection() as db:
            if value is None:
                db.execute("DELETE FROM discovery_settings WHERE key=?", (key,))
            else:
                db.execute("INSERT OR REPLACE INTO discovery_settings VALUES (?,?)", (key, value))

    def subscriptions(self):
        with self.storage.connection() as db:
            return [dict(row) for row in db.execute(
                "SELECT * FROM discovery_subscriptions ORDER BY enabled DESC, topic_key"
            )]

    def add_subscription(self, topic, criteria, now):
        key = topic.casefold()
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT * FROM discovery_subscriptions WHERE topic_key=?", (key,),
            ).fetchone()
            if existing and existing["enabled"] and existing["criteria"] == criteria:
                return existing["id"]
            if not (existing and existing["enabled"]) and db.execute(
                "SELECT count(*) FROM discovery_subscriptions WHERE enabled=1"
            ).fetchone()[0] >= MAX_ACTIVE_SUBSCRIPTIONS:
                return None
            if existing:
                work_id = existing["id"]
                self._stop_subscription_work(db, work_id)
                db.execute(
                    "UPDATE discovery_subscriptions SET criteria=?,enabled=1,next_due=? WHERE id=?",
                    (criteria, now, work_id),
                )
            else:
                work_id = uuid4().hex[:12]
                db.execute(
                    "INSERT INTO discovery_subscriptions VALUES (?,?,?,?,1,?)",
                    (work_id, key, topic, criteria, now),
                )
            return work_id

    @staticmethod
    def _stop_subscription_work(db, subscription_id):
        where = ("json_extract(data, '$.subscription_id')=? "
                 "AND stage IN ('search','pending','sending')")
        db.execute("DELETE FROM discovery_events WHERE work_id IN ("
                   "SELECT id FROM discovery_work WHERE " + where +
                   " AND json_extract(data, '$.terminal_accepted') IS NULL)", (subscription_id,))
        db.execute("UPDATE discovery_work SET stage='stopped',lease=NULL WHERE " + where,
                   (subscription_id,))

    def set_subscription_enabled(self, subscription_id, enabled, now):
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT enabled FROM discovery_subscriptions WHERE id=?",
                             (subscription_id,)).fetchone()
            if row is None:
                return "unknown"
            if bool(row["enabled"]) == enabled:
                return "saved"
            if enabled and db.execute(
                "SELECT count(*) FROM discovery_subscriptions WHERE enabled=1"
            ).fetchone()[0] >= MAX_ACTIVE_SUBSCRIPTIONS:
                return "limit"
            if not enabled:
                self._stop_subscription_work(db, subscription_id)
            db.execute("UPDATE discovery_subscriptions SET enabled=?,next_due=? WHERE id=?",
                       (enabled, now, subscription_id))
            return "saved"

    @staticmethod
    def _enqueue_subscriptions(db, now):
        rows = db.execute(
            "SELECT * FROM discovery_subscriptions WHERE enabled=1 AND next_due<=? "
            "ORDER BY next_due,id", (now,),
        ).fetchall()
        for row in rows:
            if db.execute(
                "SELECT 1 FROM discovery_settings WHERE key=?", ("mute:" + row["topic_key"],),
            ).fetchone():
                continue
            subscription_id = row["id"]
            running = db.execute(
                "SELECT 1 FROM discovery_work WHERE stage='search' "
                "AND json_extract(data, '$.subscription_id')=? LIMIT 1", (subscription_id,),
            ).fetchone()
            if running:
                continue
            data = {"subscription_id": subscription_id, "topic": row["topic"],
                    "criteria": row["criteria"], "query": row["topic"], "versions": {}}
            db.execute(
                "INSERT INTO discovery_work(id,stage,due,expires,data) VALUES (?,'search',?,?,?)",
                (f"sub-{uuid4().hex[:12]}", now, now + 36 * 3600,
                 json.dumps(data, ensure_ascii=False)),
            )
            db.execute("UPDATE discovery_subscriptions SET next_due=? WHERE id=?",
                       (now + SUBSCRIPTION_INTERVAL, subscription_id))

    def active_subscription_work(self, work):
        with self.storage.connection() as db:
            return db.execute(
                "SELECT 1 FROM discovery_work WHERE id=? AND lease=?", (work["id"], work["lease"]),
            ).fetchone() is not None

    def claim(self, day, now, day_end, allow_delivery, allow_search):
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM discovery_settings WHERE key='paused'").fetchone():
                return None
            db.execute("UPDATE discovery_work SET stage='expired', lease=NULL WHERE expires<=? "
                       "AND stage IN ('plan','search','pending')", (now,))
            db.execute("DELETE FROM discovery_events WHERE work_id IN "
                       "(SELECT id FROM discovery_work WHERE stage='expired' "
                       "AND json_extract(data, '$.terminal_accepted') IS NULL)")
            db.execute("UPDATE discovery_work SET stage='uncertain', lease=NULL "
                       "WHERE stage='sending' AND due<=?", (now,))
            if allow_search:
                db.execute("INSERT OR IGNORE INTO discovery_work(id,stage,due,expires) VALUES "
                           "(?,'plan',?,?)", (day, now, day_end))
            self._enqueue_subscriptions(db, now)
            row = db.execute(
                "SELECT * FROM discovery_work WHERE due<=? AND ("
                "(? AND stage='pending') OR (? AND stage IN ('plan','search')) OR "
                "(stage='search' AND json_extract(data, '$.subscription_id') IS NOT NULL)) "
                "ORDER BY CASE stage WHEN 'pending' THEN 0 WHEN 'search' THEN 1 ELSE 2 END, due LIMIT 1",
                (now, allow_delivery, allow_search),
            ).fetchone()
            if row is None:
                return None
            work = dict(row)
            work.update(data=json.loads(row["data"]), lease=uuid4().hex)
            stage = "sending" if work["stage"] == "pending" else work["stage"]
            db.execute("UPDATE discovery_work SET stage=?, due=?, lease=? WHERE id=?",
                       (stage, now + 120, work["lease"], work["id"]))
            return work

    def active_opportunities(self, now):
        with self.storage.connection() as db:
            rows = db.execute(
                "SELECT data FROM discovery_work WHERE stage IN ('search','pending','sending') "
                "AND expires>? AND json_extract(data, '$.subscription_id') IS NULL "
                "ORDER BY due LIMIT 20",
                (now,),
            )
            return [json.loads(row["data"]) for row in rows]

    def save_plan(self, work, now, opportunities):
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM discovery_work WHERE id=? AND lease=?",
                              (work["id"], work["lease"])).fetchone():
                return
            planned = []
            for data, expires in opportunities:
                versions = json.dumps(data["versions"])
                ongoing = db.execute(
                    "SELECT 1 FROM discovery_work WHERE stage IN ('search','pending','sending') "
                    "AND json_extract(data, '$.subscription_id') IS NULL "
                    "AND json_extract(data, '$.topic_key')=? AND expires>? "
                    "AND json(json_extract(data, '$.versions'))=json(?)",
                    (data["topic_key"], now, versions),
                ).fetchone()
                if not ongoing:
                    planned.append((json.dumps(data, ensure_ascii=False), expires))
            if not planned:
                db.execute("UPDATE discovery_work SET stage='stopped', lease=NULL WHERE id=?", (work["id"],))
                return
            for index, (data, expires) in enumerate(planned):
                if index == 0:
                    db.execute("UPDATE discovery_work SET stage='search', data=?, due=?, expires=?, "
                               "attempts=0, lease=NULL WHERE id=?", (data, now, expires, work["id"]))
                else:
                    db.execute("INSERT INTO discovery_work(id,stage,data,due,expires) VALUES (?,'search',?,?,?)",
                               (f"{work['id']}-{index + 1}", data, now, expires))

    def transition(self, work, stage, due, *, data=None, expires=None, attempts=0, event_keys=()):
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT 1 FROM discovery_work WHERE id=? AND lease=?",
                             (work["id"], work["lease"])).fetchone()
            if not old:
                return False
            if event_keys:
                for key in event_keys:
                    repeat = db.execute("SELECT 1 FROM discovery_events WHERE key=?", (key,)).fetchone()
                    legacy = db.execute("SELECT 1 FROM proactive_checks WHERE kind='source' AND key=?",
                                        (key,)).fetchone()
                    if repeat or legacy:
                        stage = "duplicate"
                        break
                if stage != "duplicate":
                    db.executemany("INSERT INTO discovery_events VALUES (?,?)",
                                   [(key, work["id"]) for key in set(event_keys)])
            if stage in {"expired", "stopped", "failed"} and not work["data"].get("terminal_accepted"):
                db.execute("DELETE FROM discovery_events WHERE work_id=?", (work["id"],))
            db.execute("UPDATE discovery_work SET stage=?, due=?, expires=?, data=?, attempts=?, lease=NULL "
                       "WHERE id=?", (stage, due, expires if expires is not None else work["expires"],
                                      json.dumps(work["data"] if data is None else data, ensure_ascii=False),
                                      attempts, work["id"]))
            return stage != "duplicate"

    def reserve_terminal(self, work, day):
        with self.storage.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM discovery_work WHERE id=? AND lease=? AND stage='sending'",
                              (work["id"], work["lease"])).fetchone():
                return False
            count = db.execute("SELECT count(*) FROM discovery_delivery_days WHERE day=?", (day,)).fetchone()[0]
            if count >= 3:
                return False
            return db.execute("INSERT OR IGNORE INTO discovery_delivery_days VALUES (?,?)",
                              (day, work["id"])).rowcount == 1

    def release_terminal(self, work, day):
        with self.storage.connection() as db:
            db.execute("DELETE FROM discovery_delivery_days WHERE day=? AND work_id=?",
                       (day, work["id"]))

    def recent(self, *, work_id=None):
        with self.storage.connection() as db:
            if work_id is not None:
                rows = db.execute("SELECT * FROM discovery_work WHERE id=?", (work_id,))
            else:
                rows = db.execute("SELECT * FROM discovery_work ORDER BY id DESC LIMIT 14")
            return [{**dict(row), "data": json.loads(row["data"])} for row in rows]
