import re
import sqlite3
import threading
from datetime import datetime
from typing import Any


# ==============================================================================
# نرمال‌سازی و قالب‌بندی پلاک ایران (هماهنگ با هسته v4)
# ==============================================================================
VALID_IRAN_LETTERS = "ابپتثجدزژسشصطعفقکگلمنوهی"
PLATE_REGEX = re.compile(rf"^\d{{2}}[{VALID_IRAN_LETTERS}]\d{{5}}$")

NORMALIZATION_MAP = {
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "ي": "ی", "ى": "ی", "ك": "ک",
    "ة": "ه", "ۀ": "ه", "ه‍": "ه", "ە": "ه",
    "آ": "ا", "أ": "ا", "إ": "ا",
    "الف": "ا",
    "معلولین": "ژ",
    "ایران": "",
    " ": "", "-": "", "_": "", "|": "",
    "\n": "", "\r": "", "\t": "",
    "\u200c": "", "\u200d": "", "\u200e": "", "\u200f": "",
}

CATEGORY_LABELS = {
    "CARGO": "باری",
    "STAFF": "کارکنان",
    "VIP_GUEST": "مهمان دائم",
    "UNKNOWN": "نامعلوم",
    "OTHER": "سایر",
}

OPERATION_LABELS = {
    "UNLOAD": "تخلیه بار (ورودی)",
    "LOAD": "بارگیری (خروجی)",
    "UNLOAD_AND_LOAD": "تخلیه + بارگیری",
    "STAFF": "تردد کارکنان",
    "UNSCHEDULED": "خارج از برنامه امروز",
    "VISITOR": "بازدیدکننده / مهمان",
    "SERVICE": "خدماتی / اداری",
    "UNKNOWN": "نامعلوم (نیازمند دلیل)",
}

STATUS_LABELS = {
    "IN_YARD": "داخل محوطه",
    "COMPLETED": "تکمیل‌شده",
    "UNCLOSED": "خروج ثبت‌نشده",
    "ORPHAN_EXIT": "ورود نامشخص",
}


def normalize_text(text: str) -> str:
    if not text:
        return ""
    cleaned = str(text)
    for src, dst in NORMALIZATION_MAP.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.strip()


def is_valid_iranian_plate(text: str) -> bool:
    return bool(PLATE_REGEX.match(text))


def format_plate_display(plate: str) -> str:
    if len(plate) == 8:
        return f"{plate[:2]} {plate[2]} {plate[3:6]} | {plate[6:]}"
    return plate


def format_duration_fa(seconds: int | None) -> str:
    if seconds is None or seconds < 0:
        return "—"
    if seconds < 60:
        return f"{seconds} ثانیه"
    mins, secs = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours} ساعت و {mins} دقیقه"
    return f"{mins} دقیقه و {secs} ثانیه" if mins < 10 else f"{mins} دقیقه"


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


# ==============================================================================
# کلاس مدیریت دیتابیس SQLite (WAL Mode + Thread-Safe)
# ==============================================================================
class GateDatabase:
    def __init__(self, db_path: str = "lpr_gate.db"):
        self.db_path = db_path
        self._write_lock = threading.RLock()
        self._init_schema()
        self._seed_demo_data()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._write_lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS vehicles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate TEXT UNIQUE NOT NULL,
                    category TEXT NOT NULL,
                    driver_name TEXT DEFAULT '',
                    vehicle_type TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scheduled_waybills (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    waybill_no TEXT UNIQUE NOT NULL,
                    plate TEXT NOT NULL,
                    scheduled_date TEXT NOT NULL,
                    operation_type TEXT NOT NULL,
                    cargo_desc TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS visits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate TEXT NOT NULL,
                    vehicle_category TEXT NOT NULL DEFAULT 'UNKNOWN',
                    driver_name TEXT DEFAULT '',
                    operation_type TEXT NOT NULL DEFAULT 'UNKNOWN',
                    entry_time TEXT,
                    entry_image TEXT,
                    exit_time TEXT,
                    exit_image TEXT,
                    duration_sec INTEGER,
                    status TEXT NOT NULL,
                    needs_review INTEGER NOT NULL DEFAULT 0,
                    notes TEXT DEFAULT '',
                    manual_waybills TEXT DEFAULT '',
                    is_edited INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS visit_waybills (
                    visit_id INTEGER NOT NULL REFERENCES visits(id) ON DELETE CASCADE,
                    waybill_id INTEGER NOT NULL REFERENCES scheduled_waybills(id) ON DELETE CASCADE,
                    PRIMARY KEY (visit_id, waybill_id)
                );

                CREATE TABLE IF NOT EXISTS raw_gate_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    event_time TEXT NOT NULL,
                    confidence_pct REAL,
                    track_id INTEGER,
                    frame_idx INTEGER,
                    lock_reason TEXT,
                    direction_method TEXT,
                    trigger_order TEXT,
                    image_path TEXT,
                    visit_id INTEGER
                );

                CREATE INDEX IF NOT EXISTS idx_visits_plate_status ON visits(plate, status);
                CREATE INDEX IF NOT EXISTS idx_visits_created ON visits(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_waybills_plate_date ON scheduled_waybills(plate, scheduled_date);
                """
            )

    def _seed_demo_data(self) -> None:
        """تزریق لیست خودروها و بارنامه‌های آزمایشی بر اساس پلاک‌های تست واقعی"""
        now = now_iso()
        today = today_str()

        # دو پلاک 26ب74416 و 12و85533 عمداً در این لیست نیستند تا به عنوان «نامعلوم» تست شوند
        demo_vehicles = [
            ("48ل57214", "CARGO", "رضا کریمی", "کامیونت ایسوزو ۶ تن", "ناوگان پخش — دارای ۲ بارنامه (تخلیه + بارگیری)"),
            ("82س18153", "CARGO", "مجید مرادی", "کامیونت الوند", "توزیع استانی — دارای ۲ بارنامه بارگیری"),
            ("88ه38243", "CARGO", "حمید رضایی", "خاور مسقف", "تأمین‌کننده — تخلیه بار ورودی"),
            ("12ط25347", "CARGO", "مهدی حیدری", "نیسان یخچال‌دار", "توزیع شهری — بارگیری خروجی"),
            ("68م55435", "CARGO", "سعید احمدی", "کامیون تک", "ارسال کارخانه — تخلیه بار ورودی"),
            ("64و41736", "STAFF", "سارا محمدی", "سواری", "کارمند واحد مالی"),
            ("12ج22538", "STAFF", "علی نادری", "سواری", "سرپرست انبار"),
            ("33ت85616", "CARGO", "حسین جلالی", "کامیونت پخش", "ثبت‌شده در ناوگان — بدون بارنامه برای امروز"),
            ("77ل91177", "CARGO", "فرهاد اکبری", "وانت پیمانکار", "ثبت‌شده — بدون بارنامه برای امروز"),
        ]

        demo_waybills = [
            ("WB-5011", "48ل57214", today, "UNLOAD", "تخلیه محموله کارخانه مرکزی"),
            ("WB-5012", "48ل57214", today, "LOAD", "بارگیری سبد پخش مسیر غرب"),
            ("WB-5015", "82س18153", today, "LOAD", "بارگیری سفارش فروشگاه‌های شمال شهر"),
            ("WB-5016", "82س18153", today, "LOAD", "بارگیری محموله تکمیلی شعبه ۲"),
            ("WB-5021", "88ه38243", today, "UNLOAD", "تخلیه بار مواد اولیه تأمین‌کننده"),
            ("WB-5024", "12ط25347", today, "LOAD", "بارگیری سفارش‌های توزیع منطقه ۳"),
            ("WB-5028", "68م55435", today, "UNLOAD", "تخلیه پالت‌های بسته‌بندی کارخانه"),
        ]

        with self._write_lock, self._connect() as conn:
            veh_count = conn.execute("SELECT COUNT(*) FROM vehicles").fetchone()[0]
            if veh_count == 0:
                for plate, cat, driver, vtype, notes in demo_vehicles:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO vehicles (plate, category, driver_name, vehicle_type, notes, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (normalize_text(plate), cat, driver, vtype, notes, now),
                    )

            wb_count = conn.execute("SELECT COUNT(*) FROM scheduled_waybills").fetchone()[0]
            if wb_count == 0:
                for wb_no, plate, sdate, op_type, desc in demo_waybills:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO scheduled_waybills
                            (waybill_no, plate, scheduled_date, operation_type, cargo_desc, status, created_at)
                        VALUES (?, ?, ?, ?, ?, 'PENDING', ?)
                        """,
                        (wb_no, normalize_text(plate), sdate, op_type, desc, now),
                    )
            else:
                conn.execute(
                    """
                    UPDATE scheduled_waybills
                    SET scheduled_date = ?
                    WHERE waybill_no LIKE 'WB-50%' AND status = 'PENDING' AND scheduled_date < ?
                    """,
                    (today, today),
                )

    @staticmethod
    def _derive_operation_from_waybills(waybills: list[sqlite3.Row]) -> str:
        ops = {wb["operation_type"] for wb in waybills}
        if "UNLOAD" in ops and "LOAD" in ops:
            return "UNLOAD_AND_LOAD"
        if "UNLOAD" in ops:
            return "UNLOAD"
        if "LOAD" in ops:
            return "LOAD"
        return "UNKNOWN"

    def _lookup_plate_context(self, conn: sqlite3.Connection, plate: str, date_str: str):
        vehicle = conn.execute("SELECT * FROM vehicles WHERE plate = ?", (plate,)).fetchone()
        pending_waybills = conn.execute(
            """
            SELECT * FROM scheduled_waybills
            WHERE plate = ? AND scheduled_date = ? AND status = 'PENDING'
            ORDER BY id ASC
            """,
            (plate, date_str),
        ).fetchall()

        if pending_waybills:
            category = vehicle["category"] if vehicle else "CARGO"
            driver_name = vehicle["driver_name"] if vehicle else ""
            operation_type = self._derive_operation_from_waybills(pending_waybills)
            needs_review = 0
        elif vehicle:
            category = vehicle["category"]
            driver_name = vehicle["driver_name"]
            if category == "STAFF":
                operation_type = "STAFF"
                needs_review = 0
            else:
                operation_type = "UNSCHEDULED"
                needs_review = 1
        else:
            category = "UNKNOWN"
            driver_name = ""
            operation_type = "UNKNOWN"
            needs_review = 1

        return vehicle, pending_waybills, category, driver_name, operation_type, needs_review

    def handle_gate_event(
        self,
        plate: str,
        direction: str,
        image_url: str | None = None,
        confidence_pct: float = 0.0,
        track_id: int = -1,
        frame_idx: int = -1,
        lock_reason: str = "",
        direction_method: str = "",
        trigger_order: str = "",
    ) -> dict[str, Any]:
        """ثبت خودکار رویداد دوربین + جفت‌سازی ورود/خروج + اتصال خودکار بارنامه‌ها"""
        plate = normalize_text(plate)
        now = now_iso()
        today = today_str()

        with self._write_lock, self._connect() as conn:
            visit_id: int | None = None

            if direction == "IN":
                # اگر این پلاک قبلاً ورود باز داشت، سطر قبلی را به عنوان خروج ثبت‌نشده می‌بندیم
                open_visits = conn.execute(
                    "SELECT id, notes FROM visits WHERE plate = ? AND status = 'IN_YARD'",
                    (plate,),
                ).fetchall()
                for ov in open_visits:
                    old_notes = (ov["notes"] or "").strip()
                    auto_note = "بسته‌شده خودکار به دلیل ثبت ورود مجدد"
                    new_notes = f"{old_notes} | {auto_note}" if old_notes else auto_note
                    conn.execute(
                        """
                        UPDATE visits
                        SET status = 'UNCLOSED', needs_review = 1, notes = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (new_notes, now, ov["id"]),
                    )

                _, pending_wbs, category, driver_name, op_type, needs_review = self._lookup_plate_context(
                    conn, plate, today
                )

                cur = conn.execute(
                    """
                    INSERT INTO visits (
                        plate, vehicle_category, driver_name, operation_type,
                        entry_time, entry_image, status, needs_review,
                        notes, manual_waybills, is_edited, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'IN_YARD', ?, '', '', 0, ?, ?)
                    """,
                    (plate, category, driver_name, op_type, now, image_url, needs_review, now, now),
                )
                visit_id = cur.lastrowid

                for wb in pending_wbs:
                    conn.execute(
                        "INSERT OR IGNORE INTO visit_waybills (visit_id, waybill_id) VALUES (?, ?)",
                        (visit_id, wb["id"]),
                    )
                    conn.execute(
                        "UPDATE scheduled_waybills SET status = 'IN_YARD' WHERE id = ?",
                        (wb["id"],),
                    )

            elif direction == "OUT":
                open_visit = conn.execute(
                    """
                    SELECT * FROM visits
                    WHERE plate = ? AND status = 'IN_YARD'
                    ORDER BY id DESC LIMIT 1
                    """,
                    (plate,),
                ).fetchone()

                if open_visit:
                    visit_id = open_visit["id"]
                    duration_sec = None
                    if open_visit["entry_time"]:
                        try:
                            t_in = datetime.strptime(open_visit["entry_time"], "%Y-%m-%d %H:%M:%S")
                            t_out = datetime.strptime(now, "%Y-%m-%d %H:%M:%S")
                            duration_sec = max(0, int((t_out - t_in).total_seconds()))
                        except ValueError:
                            duration_sec = None

                    conn.execute(
                        """
                        UPDATE visits
                        SET exit_time = ?, exit_image = ?, duration_sec = ?,
                            status = 'COMPLETED', updated_at = ?
                        WHERE id = ?
                        """,
                        (now, image_url, duration_sec, now, visit_id),
                    )
                    conn.execute(
                        """
                        UPDATE scheduled_waybills
                        SET status = 'COMPLETED'
                        WHERE id IN (SELECT waybill_id FROM visit_waybills WHERE visit_id = ?)
                        """,
                        (visit_id,),
                    )
                else:
                    # خروج بدون ورود ثبت‌شده (Orphan OUT)
                    _, pending_wbs, category, driver_name, op_type, _ = self._lookup_plate_context(
                        conn, plate, today
                    )
                    cur = conn.execute(
                        """
                        INSERT INTO visits (
                            plate, vehicle_category, driver_name, operation_type,
                            entry_time, entry_image, exit_time, exit_image, duration_sec,
                            status, needs_review, notes, manual_waybills, is_edited, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, NULL, NULL, ?, ?, NULL, 'ORPHAN_EXIT', 1, ?, '', 0, ?, ?)
                        """,
                        (
                            plate, category, driver_name, op_type,
                            now, image_url, "خروج ثبت شد اما رکورد ورود در سیستم وجود نداشت", now, now,
                        ),
                    )
                    visit_id = cur.lastrowid

                    for wb in pending_wbs:
                        conn.execute(
                            "INSERT OR IGNORE INTO visit_waybills (visit_id, waybill_id) VALUES (?, ?)",
                            (visit_id, wb["id"]),
                        )
                        conn.execute(
                            "UPDATE scheduled_waybills SET status = 'COMPLETED' WHERE id = ?",
                            (wb["id"],),
                        )

            conn.execute(
                """
                INSERT INTO raw_gate_events (
                    plate, direction, event_time, confidence_pct, track_id, frame_idx,
                    lock_reason, direction_method, trigger_order, image_path, visit_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plate, direction, now, round(confidence_pct, 1), int(track_id), int(frame_idx),
                    lock_reason, direction_method, trigger_order, image_url, visit_id,
                ),
            )

            visit_data = self._get_visit_by_id_conn(conn, visit_id) if visit_id else None
            return {
                "direction": direction,
                "direction_fa": "ورود" if direction == "IN" else "خروج",
                "event_time": now,
                "plate": plate,
                "formatted_plate": format_plate_display(plate),
                "image_url": image_url,
                "confidence_pct": round(confidence_pct, 1),
                "visit": visit_data,
            }

    def _enrich_visit_row(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        wbs = conn.execute(
            """
            SELECT sw.id, sw.waybill_no, sw.operation_type, sw.cargo_desc, sw.status
            FROM scheduled_waybills sw
            JOIN visit_waybills vw ON vw.waybill_id = sw.id
            WHERE vw.visit_id = ?
            ORDER BY sw.id ASC
            """,
            (d["id"],),
        ).fetchall()

        waybills_list = [
            {
                "id": w["id"],
                "waybill_no": w["waybill_no"],
                "operation_type": w["operation_type"],
                "operation_label": OPERATION_LABELS.get(w["operation_type"], w["operation_type"]),
                "cargo_desc": w["cargo_desc"],
                "status": w["status"],
            }
            for w in wbs
        ]

        # محاسبه مدت حضور زنده برای خودروهای داخل محوطه
        effective_duration = d["duration_sec"]
        if d["status"] == "IN_YARD" and d["entry_time"]:
            try:
                t_in = datetime.strptime(d["entry_time"], "%Y-%m-%d %H:%M:%S")
                effective_duration = max(0, int((datetime.now() - t_in).total_seconds()))
            except ValueError:
                effective_duration = None

        d["formatted_plate"] = format_plate_display(d["plate"])
        d["category_label"] = CATEGORY_LABELS.get(d["vehicle_category"], d["vehicle_category"])
        d["operation_label"] = OPERATION_LABELS.get(d["operation_type"], d["operation_type"])
        d["status_label"] = STATUS_LABELS.get(d["status"], d["status"])
        d["duration_sec_live"] = effective_duration
        d["duration_text"] = format_duration_fa(effective_duration)
        d["waybills"] = waybills_list
        d["waybill_ids"] = [w["id"] for w in waybills_list]
        return d

    def _get_visit_by_id_conn(self, conn: sqlite3.Connection, visit_id: int) -> dict[str, Any] | None:
        row = conn.execute("SELECT * FROM visits WHERE id = ?", (visit_id,)).fetchone()
        return self._enrich_visit_row(conn, row) if row else None

    def get_visits(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM visits ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._enrich_visit_row(conn, r) for r in rows]

    def get_summary_stats(self) -> dict[str, int]:
        today_prefix = f"{today_str()}%"
        with self._connect() as conn:
            in_yard = conn.execute("SELECT COUNT(*) FROM visits WHERE status = 'IN_YARD'").fetchone()[0]
            today_total = conn.execute(
                "SELECT COUNT(*) FROM visits WHERE created_at LIKE ?",
                (today_prefix,),
            ).fetchone()[0]
            needs_review = conn.execute("SELECT COUNT(*) FROM visits WHERE needs_review = 1").fetchone()[0]
            completed_today = conn.execute(
                "SELECT COUNT(*) FROM visits WHERE status = 'COMPLETED' AND created_at LIKE ?",
                (today_prefix,),
            ).fetchone()[0]
        return {
            "in_yard": in_yard,
            "today_total": today_total,
            "needs_review": needs_review,
            "completed_today": completed_today,
        }

    def get_reference_data(self) -> dict[str, Any]:
        today = today_str()
        with self._connect() as conn:
            vehicles = [dict(r) for r in conn.execute("SELECT * FROM vehicles ORDER BY category, id").fetchall()]
            for v in vehicles:
                v["formatted_plate"] = format_plate_display(v["plate"])
                v["category_label"] = CATEGORY_LABELS.get(v["category"], v["category"])

            waybills = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM scheduled_waybills WHERE scheduled_date = ? ORDER BY id ASC",
                    (today,),
                ).fetchall()
            ]
            for w in waybills:
                w["formatted_plate"] = format_plate_display(w["plate"])
                w["operation_label"] = OPERATION_LABELS.get(w["operation_type"], w["operation_type"])

        return {"today": today, "vehicles": vehicles, "waybills": waybills}

    def update_visit(self, visit_id: int, payload: dict[str, Any]) -> dict[str, Any] | None:
        """ویرایش کامل یک سطر توسط اپراتور (اصلاح پلاک، بارنامه‌ها، نوع عملیات و توضیحات)"""
        now = now_iso()
        today = today_str()

        with self._write_lock, self._connect() as conn:
            existing = conn.execute("SELECT * FROM visits WHERE id = ?", (visit_id,)).fetchone()
            if not existing:
                return None

            new_plate = normalize_text(payload.get("plate", existing["plate"])) or existing["plate"]
            plate_changed = new_plate != existing["plate"]
            rematch_on_change = bool(payload.get("rematch_on_plate_change", True))

            vehicle_category = payload.get("vehicle_category", existing["vehicle_category"])
            driver_name = payload.get("driver_name", existing["driver_name"])
            operation_type = payload.get("operation_type", existing["operation_type"])
            notes = payload.get("notes", existing["notes"])
            manual_waybills = payload.get("manual_waybills", existing["manual_waybills"])
            status = payload.get("status", existing["status"])

            # مدیریت بارنامه‌های متصل به این تردد
            old_wb_ids = [
                r["waybill_id"]
                for r in conn.execute("SELECT waybill_id FROM visit_waybills WHERE visit_id = ?", (visit_id,)).fetchall()
            ]

            if plate_changed and rematch_on_change:
                # بازگردانی بارنامه‌های قبلی و تطبیق خودکار روی پلاک جدید
                for wid in old_wb_ids:
                    conn.execute("UPDATE scheduled_waybills SET status = 'PENDING' WHERE id = ?", (wid,))
                conn.execute("DELETE FROM visit_waybills WHERE visit_id = ?", (visit_id,))

                _, pending_wbs, auto_cat, auto_driver, auto_op, _ = self._lookup_plate_context(conn, new_plate, today)
                vehicle_category = auto_cat
                driver_name = auto_driver or driver_name
                operation_type = auto_op

                wb_target_status = "COMPLETED" if status == "COMPLETED" else "IN_YARD"
                for wb in pending_wbs:
                    conn.execute(
                        "INSERT OR IGNORE INTO visit_waybills (visit_id, waybill_id) VALUES (?, ?)",
                        (visit_id, wb["id"]),
                    )
                    conn.execute(
                        "UPDATE scheduled_waybills SET status = ? WHERE id = ?",
                        (wb_target_status, wb["id"]),
                    )
            elif "waybill_ids" in payload and payload["waybill_ids"] is not None:
                new_wb_ids = [int(x) for x in payload["waybill_ids"]]
                removed = set(old_wb_ids) - set(new_wb_ids)
                for wid in removed:
                    conn.execute("DELETE FROM visit_waybills WHERE visit_id = ? AND waybill_id = ?", (visit_id, wid))
                    conn.execute("UPDATE scheduled_waybills SET status = 'PENDING' WHERE id = ?", (wid,))

                wb_target_status = "COMPLETED" if status == "COMPLETED" else "IN_YARD"
                for wid in new_wb_ids:
                    conn.execute(
                        "INSERT OR IGNORE INTO visit_waybills (visit_id, waybill_id) VALUES (?, ?)",
                        (visit_id, wid),
                    )
                    conn.execute(
                        "UPDATE scheduled_waybills SET status = ? WHERE id = ?",
                        (wb_target_status, wid),
                    )

            # تعیین وضعیت نیازمند بررسی
            if "needs_review" in payload and payload["needs_review"] is not None:
                needs_review = 1 if payload["needs_review"] else 0
            else:
                has_explanation = bool((notes or "").strip()) or bool((manual_waybills or "").strip())
                needs_review = 0 if (has_explanation or operation_type != "UNKNOWN") else 1

            conn.execute(
                """
                UPDATE visits
                SET plate = ?, vehicle_category = ?, driver_name = ?, operation_type = ?,
                    notes = ?, manual_waybills = ?, status = ?, needs_review = ?,
                    is_edited = 1, updated_at = ?
                WHERE id = ?
                """,
                (
                    new_plate, vehicle_category, driver_name, operation_type,
                    notes, manual_waybills, status, needs_review, now, visit_id,
                ),
            )
            return self._get_visit_by_id_conn(conn, visit_id)

    def force_exit_visit(self, visit_id: int) -> dict[str, Any] | None:
        """ثبت خروج دستی توسط اپراتور برای خودروی حاضر در محوطه"""
        now = now_iso()
        with self._write_lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM visits WHERE id = ?", (visit_id,)).fetchone()
            if not row:
                return None

            duration_sec = None
            if row["entry_time"]:
                try:
                    t_in = datetime.strptime(row["entry_time"], "%Y-%m-%d %H:%M:%S")
                    t_out = datetime.strptime(now, "%Y-%m-%d %H:%M:%S")
                    duration_sec = max(0, int((t_out - t_in).total_seconds()))
                except ValueError:
                    duration_sec = None

            old_notes = (row["notes"] or "").strip()
            tag = "خروج دستی توسط اپراتور"
            new_notes = f"{old_notes} | {tag}" if (old_notes and tag not in old_notes) else (old_notes or tag)

            conn.execute(
                """
                UPDATE visits
                SET exit_time = ?, duration_sec = ?, status = 'COMPLETED',
                    notes = ?, is_edited = 1, updated_at = ?
                WHERE id = ?
                """,
                (now, duration_sec, new_notes, now, visit_id),
            )
            conn.execute(
                """
                UPDATE scheduled_waybills
                SET status = 'COMPLETED'
                WHERE id IN (SELECT waybill_id FROM visit_waybills WHERE visit_id = ?)
                """,
                (visit_id,),
            )
            return self._get_visit_by_id_conn(conn, visit_id)

    def create_manual_visit(self, payload: dict[str, Any]) -> dict[str, Any]:
        """ثبت تردد دستی (ورود یا خروج) توسط اپراتور"""
        plate = normalize_text(payload.get("plate", ""))
        direction = payload.get("direction", "IN").upper()
        res = self.handle_gate_event(
            plate=plate,
            direction=direction,
            image_url=None,
            confidence_pct=100.0,
            track_id=-1,
            frame_idx=-1,
            lock_reason="MANUAL_ENTRY",
            direction_method="OPERATOR",
            trigger_order="MANUAL",
        )
        visit = res.get("visit")
        if visit and (payload.get("notes") or payload.get("manual_waybills") or payload.get("operation_type")):
            update_data = {
                "notes": payload.get("notes", ""),
                "manual_waybills": payload.get("manual_waybills", ""),
            }
            if payload.get("operation_type"):
                update_data["operation_type"] = payload["operation_type"]
            if payload.get("driver_name"):
                update_data["driver_name"] = payload["driver_name"]
            updated = self.update_visit(visit["id"], update_data)
            if updated:
                res["visit"] = updated
        return res