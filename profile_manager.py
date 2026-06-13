# profile_manager.py
import json
import os

class ProfileManager:
    FILE_NAME = "users_data.json"

    @classmethod
    def get_file_path(cls):
        return os.path.join(os.path.dirname(__file__), cls.FILE_NAME)

    @classmethod
    def _load_all_users(cls):
        path = cls.get_file_path()
        if not os.path.exists(path):
            return {}
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"[ProfileManager] Ошибка загрузки: {e}")
            return {}

    @classmethod
    def _save_all_users(cls, users_data):
        path = cls.get_file_path()
        try:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(users_data, f, ensure_ascii=False, indent=2)
            print(f"[DEBUG] Файл {path} сохранён")
        except Exception as e:
            print(f"[ProfileManager] Ошибка сохранения: {e}")

    @classmethod
    def get_user_data(cls, user_email):
        users = cls._load_all_users()
        if user_email not in users:
            users[user_email] = {
                "profile": {
                    "display_name": "",
                    "email": user_email,
                    "avatar_letter": user_email[0].upper() if user_email != "guest" else "G",
                    "favorites": [],
                    "recently_viewed": [],
                    "notifications": {
                        "price_alerts": True,
                        "news_digest": False,
                        "ipo_reminders": True,
                        "email_notifications": False
                    },
                    "theme": "dark",
                    "language": "ru",
                    "auth_token": "",
                    "gigachat_auth_key": ""
                },
                "portfolio": []
            }
            cls._save_all_users(users)
        user_data = users[user_email]
        # Защита: убеждаемся, что portfolio — список
        if not isinstance(user_data.get("portfolio"), list):
            user_data["portfolio"] = []
        return user_data

    @classmethod
    def save_user_data(cls, user_email, profile, portfolio):
        # Защита: portfolio должен быть списком
        if not isinstance(portfolio, list):
            portfolio = []
        users = cls._load_all_users()
        users[user_email] = {
            "profile": profile,
            "portfolio": portfolio
        }
        cls._save_all_users(users)
        print(f"[DEBUG] Сохранён пользователь {user_email}")

    # Устаревшие методы (оставлены для совместимости, но не используются)
    @classmethod
    def load(cls, default_profile=None):
        old_path = os.path.join(os.path.dirname(__file__), "user_profile.json")
        if os.path.exists(old_path):
            try:
                with open(old_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                pass
        return default_profile.copy() if default_profile else {}

    @classmethod
    def save(cls, profile_data):
        old_path = os.path.join(os.path.dirname(__file__), "user_profile.json")
        try:
            with open(old_path, 'w', encoding='utf-8') as f:
                json.dump(profile_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[ProfileManager] Ошибка сохранения: {e}")