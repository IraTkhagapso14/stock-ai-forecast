# user_manager.py
import json
import os
import hashlib
import secrets
from typing import Optional, Dict, List

class UserManager:
    def __init__(self, storage_path: str = "users.json"):
        self.storage_path = storage_path
        self._ensure_storage()

    def _ensure_storage(self) -> None:
        if not os.path.exists(self.storage_path):
            self._save_users({})

    def _load_users(self) -> Dict[str, Dict]:
        try:
            with open(self.storage_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save_users(self, users: Dict[str, Dict]) -> None:
        with open(self.storage_path, 'w', encoding='utf-8') as f:
            json.dump(users, f, indent=2, ensure_ascii=False)

    @staticmethod
    def _hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
        if salt is None:
            salt = secrets.token_hex(16)
        salted = password + salt
        hash_obj = hashlib.sha256(salted.encode('utf-8'))
        return hash_obj.hexdigest(), salt

    def register(self, email: str, password: str, name: str) -> tuple[bool, str]:
        users = self._load_users()
        if email in users:
            return False, "Пользователь с таким email уже существует"
        password_hash, salt = self._hash_password(password)
        users[email] = {
            "name": name,
            "password_hash": password_hash,
            "salt": salt
        }
        self._save_users(users)
        return True, "Регистрация успешна"

    def authenticate(self, email: str, password: str) -> tuple[bool, Optional[str]]:
        users = self._load_users()
        user_data = users.get(email)
        if not user_data:
            return False, None
        salt = user_data["salt"]
        expected_hash = user_data["password_hash"]
        input_hash, _ = self._hash_password(password, salt)
        if input_hash == expected_hash:
            return True, user_data["name"]
        return False, None

    def get_profile(self, email: str) -> Optional[Dict]:
        users = self._load_users()
        return users.get(email)