import requests
import json
import time

BASE_URL = 'http://localhost:5000/api'
SESSION = requests.Session()

def register_and_login():
    # 1. Signup
    username = f"test_user_{int(time.time())}"
    print(f"Signing up as {username}...")
    signup_data = {
        "username": username,
        "email": f"{username}@example.com",
        "password": "password123"
    }
    resp = SESSION.post(f"{BASE_URL}/signup", json=signup_data)
    print(f"Signup response: {resp.status_code} - {resp.text}")
    if resp.status_code != 200:
        return False

    # 2. Login (should be auto-logged in, but good to check)
    # 3. Register Profile
    print("Registering profile...")
    profile_data = {
        "name": "Test User",
        "age": 30,
        "place": "Test Place",
        "occupation": "Tester"
    }
    resp = SESSION.post(f"{BASE_URL}/register", json=profile_data)
    print(f"Profile registration response: {resp.status_code} - {resp.text}")
    return resp.status_code == 200

def submit_assessment():
    print("Submitting assessment...")
    data = {
        "keystrokes": [
            {"key": "t", "press_time": 0.1, "release_time": 0.2},
            {"key": "e", "press_time": 0.3, "release_time": 0.4},
            {"key": "s", "press_time": 0.5, "release_time": 0.6},
            {"key": "t", "press_time": 0.7, "release_time": 0.8}
        ],
        "reference_text": "test"
    }
    resp = SESSION.post(f"{BASE_URL}/predict", json=data)
    print(f"Prediction response: {resp.status_code}")
    return resp.status_code == 200

def check_history():
    print("Checking history and stats...")
    resp = SESSION.get(f"{BASE_URL}/assessment-stats")
    print(f"Stats response: {resp.status_code}")
    if resp.status_code == 200:
        print(json.dumps(resp.json(), indent=2))
        return True
    else:
        print(resp.text)
        return False

if __name__ == "__main__":
    if register_and_login():
        submit_assessment()
        submit_assessment()
        check_history()
