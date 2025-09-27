import sqlite3
import json
from datetime import datetime, timedelta
import random
import os

class DatabaseManager:
    def __init__(self, db_path='palm_oil_grading.db'):
        self.db_path = db_path

    def get_connection(self):
        """Get database connection"""
        return sqlite3.connect(self.db_path)

    def init_database(self):
        """Initialize database with required tables"""
        conn = self.get_connection()
        cursor = conn.cursor()

        # Create tasks table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_name TEXT NOT NULL,
                identification_date TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                total_fruits INTEGER DEFAULT 0,
                janjang_kosong INTEGER DEFAULT 0,
                kurang_masak INTEGER DEFAULT 0,
                tbs_abnormal INTEGER DEFAULT 0,
                tbs_masak INTEGER DEFAULT 0,
                tbs_mentah INTEGER DEFAULT 0,
                terlalu_masak INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                completed_at TEXT,
                session_duration INTEGER DEFAULT 0
            )
        ''')

        # Create detection_logs table for detailed tracking
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detection_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER,
                detection_time TEXT NOT NULL,
                class_detected TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_data TEXT,
                FOREIGN KEY (task_id) REFERENCES tasks (id)
            )
        ''')

        # Create sessions table for active session management
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                start_time TEXT NOT NULL,
                end_time TEXT,
                task_id INTEGER,
                FOREIGN KEY (task_id) REFERENCES tasks (id)
            )
        ''')

        conn.commit()
        conn.close()
        print("Database initialized successfully")

    def generate_session_name(self):
        """Generate auto session name with date-running number format"""
        conn = self.get_connection()
        cursor = conn.cursor()

        today = datetime.now().strftime('%Y%m%d')

        # Get count of sessions created today
        cursor.execute('''
            SELECT COUNT(*) FROM tasks
            WHERE task_name LIKE ?
        ''', (f'{today}-%',))

        count = cursor.fetchone()[0]
        running_no = count + 1

        conn.close()
        return f"{today}-{running_no:03d}"

    def create_task(self, task_name=None):
        """Create a new detection task with auto-generated name"""
        conn = self.get_connection()
        cursor = conn.cursor()

        current_time = datetime.now().isoformat()

        # Auto-generate task name if not provided
        if not task_name:
            task_name = self.generate_session_name()

        cursor.execute('''
            INSERT INTO tasks (task_name, identification_date, status, created_at)
            VALUES (?, ?, ?, ?)
        ''', (task_name, current_time[:10], 'active', current_time))

        task_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return task_id

    def get_task_name(self, task_id):
        """Get task name by ID"""
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute('SELECT task_name FROM tasks WHERE id = ?', (task_id,))
        result = cursor.fetchone()
        conn.close()

        return result[0] if result else None

    def complete_task(self, task_id, detection_stats):
        """Complete a task with final statistics"""
        conn = self.get_connection()
        cursor = conn.cursor()

        current_time = datetime.now().isoformat()

        # Calculate total fruits and percentages
        total_fruits = detection_stats.get('total_fruits', 0)

        cursor.execute('''
            UPDATE tasks SET
                status = ?,
                total_fruits = ?,
                janjang_kosong = ?,
                kurang_masak = ?,
                tbs_abnormal = ?,
                tbs_masak = ?,
                tbs_mentah = ?,
                terlalu_masak = ?,
                completed_at = ?
            WHERE id = ?
        ''', (
            'completed',
            total_fruits,
            detection_stats.get('janjang_kosong', 0),
            detection_stats.get('kurang_masak', 0),
            detection_stats.get('tbs_abnormal', 0),
            detection_stats.get('tbs_masak', 0),
            detection_stats.get('tbs_mentah', 0),
            detection_stats.get('terlalu_masak', 0),
            current_time,
            task_id
        ))

        conn.commit()
        conn.close()

    def log_detection(self, task_id, class_detected, confidence, bbox_data=None):
        """Log individual detection result"""
        conn = self.get_connection()
        cursor = conn.cursor()

        current_time = datetime.now().isoformat()
        bbox_json = json.dumps(bbox_data) if bbox_data else None

        cursor.execute('''
            INSERT INTO detection_logs (task_id, detection_time, class_detected, confidence, bbox_data)
            VALUES (?, ?, ?, ?, ?)
        ''', (task_id, current_time, class_detected, confidence, bbox_json))

        conn.commit()
        conn.close()

    def get_recent_tasks(self, limit=5):
        """Get recent tasks for dashboard with all 6 categories and session status"""
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            SELECT
                task_name,
                identification_date,
                status,
                total_fruits,
                janjang_kosong,
                kurang_masak,
                tbs_abnormal,
                tbs_masak,
                tbs_mentah,
                terlalu_masak,
                created_at,
                completed_at
            FROM tasks
            WHERE status = 'completed'
            ORDER BY completed_at DESC
            LIMIT ?
        ''', (limit,))

        rows = cursor.fetchall()
        conn.close()

        records = []
        for row in rows:
            total = row[3] or 0
            empty_bunches = row[4] or 0
            underripe = row[5] or 0
            abnormal = row[6] or 0
            ripe = row[7] or 0
            unripe = row[8] or 0
            overripe = row[9] or 0

            # Calculate session status
            total_unripe = empty_bunches + underripe + unripe + abnormal
            total_ripe = ripe
            total_overripe = overripe

            if total > 0:
                unripe_percent = round((total_unripe / total) * 100, 1)
                ripe_percent = round((total_ripe / total) * 100, 1)
                overripe_percent = round((total_overripe / total) * 100, 1)

                # Determine dominant status
                if ripe_percent >= unripe_percent and ripe_percent >= overripe_percent:
                    session_status = 'Ripe'
                    session_percentage = ripe_percent
                    status_color = 'green'
                elif overripe_percent >= unripe_percent:
                    session_status = 'Overripe'
                    session_percentage = overripe_percent
                    status_color = 'orange'
                else:
                    session_status = 'UnRipe'
                    session_percentage = unripe_percent
                    status_color = 'red'
            else:
                session_status = 'UnRipe'
                session_percentage = 0
                status_color = 'red'

            records.append({
                'task_name': row[0],
                'identification_date': row[1],
                'status': row[2],
                'total_fruits': total,
                'empty_bunches': empty_bunches,
                'underripe': underripe,
                'abnormal_bunches': abnormal,
                'ripe': ripe,
                'unripe': unripe,
                'overripe': overripe,
                'start_time': row[10],
                'end_time': row[11],
                'session_status': session_status,
                'session_percentage': session_percentage,
                'status_color': status_color
            })

        return records

    def get_all_tasks(self, search='', date_filter=''):
        """Get all tasks with optional filtering - enhanced for records page"""
        conn = self.get_connection()
        cursor = conn.cursor()

        query = '''
            SELECT
                id,
                task_name,
                identification_date,
                status,
                total_fruits,
                janjang_kosong,
                kurang_masak,
                tbs_abnormal,
                tbs_masak,
                tbs_mentah,
                terlalu_masak,
                created_at,
                completed_at
            FROM tasks
            WHERE 1=1
        '''

        params = []

        if search:
            query += ' AND task_name LIKE ?'
            params.append(f'%{search}%')

        if date_filter:
            query += ' AND identification_date = ?'
            params.append(date_filter)

        query += ' ORDER BY created_at DESC'

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        records = []
        for row in rows:
            total = row[4] or 0
            empty_bunches = row[5] or 0
            underripe = row[6] or 0
            abnormal = row[7] or 0
            ripe = row[8] or 0
            unripe = row[9] or 0
            overripe = row[10] or 0

            # Calculate session status
            total_unripe = empty_bunches + underripe + unripe + abnormal
            total_ripe = ripe
            total_overripe = overripe

            if total > 0:
                unripe_percent = round((total_unripe / total) * 100, 1)
                ripe_percent = round((total_ripe / total) * 100, 1)
                overripe_percent = round((total_overripe / total) * 100, 1)

                # Determine dominant status
                if ripe_percent >= unripe_percent and ripe_percent >= overripe_percent:
                    overall_status = 'Ripe'
                    overall_percentage = ripe_percent
                    status_color = 'green'
                elif overripe_percent >= unripe_percent:
                    overall_status = 'Overripe'
                    overall_percentage = overripe_percent
                    status_color = 'orange'
                else:
                    overall_status = 'UnRipe'
                    overall_percentage = unripe_percent
                    status_color = 'red'
            else:
                overall_status = 'UnRipe'
                overall_percentage = 0
                status_color = 'red'

            # Format datetime
            start_time = row[11] if row[11] else 'N/A'
            end_time = row[12] if row[12] else 'N/A'

            records.append({
                'id': row[0],
                'task_name': row[1],
                'identification_date': row[2],
                'status': row[3],
                'total_fruits': total,
                'empty_bunches': empty_bunches,
                'underripe': underripe,
                'abnormal_bunches': abnormal,
                'ripe': ripe,
                'unripe': unripe,
                'overripe': overripe,
                'start_datetime': start_time,
                'end_datetime': end_time,
                'overall_status': overall_status,
                'overall_percentage': overall_percentage,
                'status_color': status_color
            })

        return records

    def delete_task(self, task_id):
        """Delete a task and its related detection logs"""
        conn = self.get_connection()
        cursor = conn.cursor()

        try:
            # Delete detection logs first (foreign key constraint)
            cursor.execute('DELETE FROM detection_logs WHERE task_id = ?', (task_id,))

            # Delete the task
            cursor.execute('DELETE FROM tasks WHERE id = ?', (task_id,))

            deleted_count = cursor.rowcount
            conn.commit()
            conn.close()

            return deleted_count > 0
        except Exception as e:
            conn.rollback()
            conn.close()
            raise e

    def has_data(self):
        """Check if database has any data"""
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute('SELECT COUNT(*) FROM tasks')
        count = cursor.fetchone()[0]

        conn.close()
        return count > 0

    def create_sample_data(self):
        """Create sample data for demo purposes"""
        conn = self.get_connection()
        cursor = conn.cursor()

        # Sample task data for demonstration
        sample_tasks = [
            {
                'task_name': '#12590',
                'date': '2023-10-27',
                'status': 'completed',
                'total': 180,
                'janjang_kosong': 0,
                'kurang_masak': 15,
                'tbs_abnormal': 3,
                'tbs_masak': 153,
                'tbs_mentah': 3,
                'terlalu_masak': 6
            },
            {
                'task_name': '#12589',
                'date': '2023-10-27',
                'status': 'completed',
                'total': 150,
                'janjang_kosong': 0,
                'kurang_masak': 5,
                'tbs_abnormal': 2,
                'tbs_masak': 142,
                'tbs_mentah': 1,
                'terlalu_masak': 0
            },
            {
                'task_name': '#12588',
                'date': '2023-10-26',
                'status': 'processing',
                'total': 210,
                'janjang_kosong': 2,
                'kurang_masak': 50,
                'tbs_abnormal': 8,
                'tbs_masak': 126,
                'tbs_mentah': 24,
                'terlalu_masak': 0
            },
            {
                'task_name': '#12587',
                'date': '2023-10-26',
                'status': 'completed',
                'total': 195,
                'janjang_kosong': 1,
                'kurang_masak': 35,
                'tbs_abnormal': 5,
                'tbs_masak': 140,
                'tbs_mentah': 10,
                'terlalu_masak': 4
            },
            {
                'task_name': '#12586',
                'date': '2023-10-25',
                'status': 'completed',
                'total': 220,
                'janjang_kosong': 3,
                'kurang_masak': 40,
                'tbs_abnormal': 7,
                'tbs_masak': 155,
                'tbs_mentah': 12,
                'terlalu_masak': 3
            }
        ]

        for task in sample_tasks:
            created_time = f"{task['date']}T{random.randint(8, 17):02d}:{random.randint(0, 59):02d}:00"
            completed_time = created_time if task['status'] == 'completed' else None

            cursor.execute('''
                INSERT INTO tasks (
                    task_name, identification_date, status, total_fruits,
                    janjang_kosong, kurang_masak, tbs_abnormal, tbs_masak,
                    tbs_mentah, terlalu_masak, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                task['task_name'], task['date'], task['status'], task['total'],
                task['janjang_kosong'], task['kurang_masak'], task['tbs_abnormal'],
                task['tbs_masak'], task['tbs_mentah'], task['terlalu_masak'],
                created_time, completed_time
            ))

        conn.commit()
        conn.close()
        print("Sample data created successfully")

    def get_statistics_summary(self):
        """Get overall statistics for dashboard"""
        conn = self.get_connection()
        cursor = conn.cursor()

        # Get totals from last 24 hours
        yesterday = (datetime.now() - timedelta(days=1)).isoformat()

        cursor.execute('''
            SELECT
                SUM(total_fruits) as total,
                SUM(tbs_masak) as mature,
                SUM(kurang_masak + tbs_mentah) as underripe,
                SUM(terlalu_masak) as overripe
            FROM tasks
            WHERE completed_at > ? AND status = 'completed'
        ''', (yesterday,))

        row = cursor.fetchone()
        conn.close()

        total = row[0] or 0
        mature = row[1] or 0
        underripe = row[2] or 0
        overripe = row[3] or 0

        return {
            'total_fruits': total,
            'mature_fruits': mature,
            'underripe_fruits': underripe,
            'overripe_fruits': overripe,
            'mature_percentage': round((mature / total * 100), 1) if total > 0 else 0,
            'underripe_percentage': round((underripe / total * 100), 1) if total > 0 else 0,
            'overripe_percentage': round((overripe / total * 100), 1) if total > 0 else 0
        }