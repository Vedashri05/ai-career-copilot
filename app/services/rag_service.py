import json

def get_relevant_data(user_text):
    with open("data/careers.json", "r") as f:
        data = json.load(f)

    # simple matching
    results = []

    for item in data:
        if any(skill.lower() in user_text.lower() for skill in item["skills"]):
            results.append(item)

    return results