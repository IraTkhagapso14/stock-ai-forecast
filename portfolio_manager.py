# portfolio_manager.py
import json
import os

class PortfolioManager:
    @staticmethod
    def _safe(email):
        return email.replace('@', '_').replace('.', '_')

    @staticmethod
    def get_path(email):
        return f"portfolio_{PortfolioManager._safe(email)}.json"

    @staticmethod
    def load(email):
        path = PortfolioManager.get_path(email)
        if not os.path.exists(path):
            print(f"[PortfolioManager] Файл {path} не найден, создаём пустой портфель")
            return []
        try:
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if not content:
                    print(f"[PortfolioManager] Файл {path} пуст, возвращаем пустой портфель")
                    return []
                data = json.loads(content)
                print(f"[PortfolioManager] Загружено {len(data)} позиций для {email}")
                return data
        except json.JSONDecodeError as e:
            print(f"[PortfolioManager] Ошибка JSON в {path}: {e}. Возвращаем пустой портфель")
            return []
        except Exception as e:
            print(f"[PortfolioManager] Ошибка загрузки: {e}")
            return []

    @staticmethod
    def save(email, portfolio):
        path = PortfolioManager.get_path(email)
        try:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(portfolio, f, ensure_ascii=False, indent=2)
            print(f"[PortfolioManager] Сохранён портфель {email} ({len(portfolio)} позиций) в {path}")
            return True
        except Exception as e:
            print(f"[PortfolioManager] Ошибка сохранения: {e}")
            return False