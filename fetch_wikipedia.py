import wikipedia
import os

topics = [
    "World War II",
    "The Holocaust (historical overview)",
    "Cold War",
    "Fall of the Berlin Wall",
    "Industrial Revolution",
    "French Revolution",
    "American Civil War",
    "Renaissance",
    "Space Race"
]

os.makedirs("documents", exist_ok=True)

for topic in topics:
    try:
        content = wikipedia.page(topic).content
        filename = f"documents/{topic.replace(' ', '_')}.txt"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Saved {filename}")
    except Exception as e:
        print(f"Failed to fetch {topic}: {e}")