import requests
from bs4 import BeautifulSoup
import os
import re

# Создаем директорию для хранения документов
os.makedirs('knowledge_base', exist_ok=True)

# Список URL страниц для скачивания
urls = [
    'https://starwars.fandom.com/wiki/Darth_Vader',
    'https://starwars.fandom.com/wiki/Luke_Skywalker',
    'https://starwars.fandom.com/wiki/Han_Solo',
    'https://starwars.fandom.com/wiki/Leia_Skywalker_Organa_Solo',
    'https://starwars.fandom.com/wiki/Anakin_Skywalker',
    'https://starwars.fandom.com/wiki/Chewbacca',
    'https://starwars.fandom.com/wiki/Obi-Wan_Kenobi',
    'https://starwars.fandom.com/wiki/Landonis_Balthazar_Calrissian',
    'https://starwars.fandom.com/wiki/Yoda',
    'https://starwars.fandom.com/wiki/C-3PO',
    'https://starwars.fandom.com/wiki/R2-D2',
    'https://starwars.fandom.com/wiki/Wilhuff_Tarkin',
    'https://starwars.fandom.com/wiki/Star_Wars:_Episode_II_Attack_of_the_Clones',
    'https://starwars.fandom.com/wiki/Star_Wars:_Episode_III_Revenge_of_the_Sith',
    'https://starwars.fandom.com/wiki/Star_Wars:_Episode_IV_A_New_Hope',
    'https://starwars.fandom.com/wiki/Star_Wars:_Episode_V_The_Empire_Strikes_Back',
    'https://starwars.fandom.com/wiki/Star_Wars:_Episode_VI_Return_of_the_Jedi',
    'https://starwars.fandom.com/wiki/Star_Wars:_Episode_VII_The_Force_Awakens',
    'https://starwars.fandom.com/wiki/Star_Wars:_Episode_VIII_The_Last_Jedi',
    'https://starwars.fandom.com/wiki/Star_Wars:_Episode_IX_The_Rise_of_Skywalker',
    'https://starwars.fandom.com/wiki/Star_Wars:_The_Clone_Wars_(film)',
    'https://starwars.fandom.com/wiki/Rogue_One:_A_Star_Wars_Story',
    'https://starwars.fandom.com/wiki/The_Mandalorian_and_Grogu',
    'https://starwars.fandom.com/wiki/Solo:_A_Star_Wars_Story',
    'https://starwars.fandom.com/wiki/Untitled_Star_Wars_film_(Dave_Filoni)',
    'https://starwars.fandom.com/wiki/Untitled_Star_Wars_film_(Sharmeen_Obaid-Chinoy)',
    'https://starwars.fandom.com/wiki/Untitled_Star_Wars_film_(James_Mangold)',
    'https://starwars.fandom.com/wiki/Lando_(film)',
    'https://starwars.fandom.com/wiki/Caravan_of_Courage:_An_Ewok_Adventure',
    'https://starwars.fandom.com/wiki/Ewoks:_The_Battle_for_Endor',
    'https://starwars.fandom.com/wiki/The_Star_Wars_Holiday_Special'
]

def clean_text(text):
    # Удаление лишних пробелов и переносов строк
    text = re.sub(r'\s+', ' ', text)
    # Удаление ссылок и цитат
    text = re.sub(r'\[\d+\]', '', text)
    # Другие необходимые очистки
    return text.strip()

for idx, url in enumerate(urls):
    response = requests.get(url)
    soup = BeautifulSoup(response.text, 'html.parser')

    # Извлечение названия страницы (для имени файла)
    title = soup.find('h1', class_='page-header__title').text.strip()
    filename = f"{idx+1:02d}_{title.replace(' ', '_')}.txt"

    # Извлечение основного контента
    content_div = soup.find('div', class_='mw-parser-output')
    paragraphs = content_div.find_all('p')

    # Собираем и очищаем текст
    text = '\n\n'.join([clean_text(p.text) for p in paragraphs if p.text.strip()])

    # Сохраняем в файл
    with open(f'knowledge_base/{filename}', 'w', encoding='utf-8') as f:
        f.write(text)

    print(f"Скачан документ: {filename}")