import json
import os
import re
from faker import Faker

faker = Faker()

# Словарь замен
replacements = {
    # Персонажи
    "Darth Vader": "Xarn Velgor",
    "Luke Skywalker": "Tarn Sunseeker",
    "Princess Leia": "Lady Astrid",
    "Han Solo": "Jax Korbin",
    # Планеты и локации
    "Tatooine": "Dustara",
    "Death Star": "Void Core",
    "Millennium Falcon": "Quantum Swift",
    # Термины и понятия
    "The Force": "Synth Flux",
    "Jedi": "Astral Knight",
    "Sith": "Void Adept",
    "Lightsaber": "Plasma Blade"
}

# Сохраняем словарь замен в JSON
with open('terms_map.json', 'w') as f:
    json.dump(replacements, f, indent=4)

# Функция для замены терминов в тексте
def replace_terms(text, replacements):
    # Сортируем замены по длине ключа (от самых длинных к коротким)
    # чтобы избежать частичных замен
    sorted_replacements = sorted(replacements.items(), key=lambda x: len(x[0]), reverse=True)

    for original, replacement in sorted_replacements:
        # Используем регулярное выражение для замены с учетом границ слов
        pattern = re.compile(r'\b' + re.escape(original) + r'\b', re.IGNORECASE)
        text = pattern.sub(replacement, text)

    return text

# Обрабатываем все файлы в директории
for filename in os.listdir('knowledge_base'):
    if filename.endswith('.txt'):
        file_path = os.path.join('knowledge_base', filename)

        # Читаем содержимое файла
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Заменяем термины
        modified_content = replace_terms(content, replacements)

        # Сохраняем измененное содержимое
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(modified_content)

        print(f"Обработан файл: {filename}")