import os
import json
import re
import shutil

def replace_terms_in_files():
    try:
        with open('terms_map.json', 'r', encoding='utf-8') as f:
            terms_map = json.load(f)
    except FileNotFoundError:
        print("Файл terms_map.json не найден!")
        return

    output_dir = 'knowledge_base'
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    sorted_terms = sorted(terms_map.items(), key=lambda x: len(x[0]), reverse=True)

    witcher_dir = 'witcher'
    if not os.path.exists(witcher_dir):
        print(f"Папка {witcher_dir} не существует!")
        return

    for filename in os.listdir(witcher_dir):
        filepath = os.path.join(witcher_dir, filename)

        if os.path.isfile(filepath):
            try:
                new_filename = filename
                for term, replacement in sorted_terms:
                    if term in new_filename:
                        term_index = new_filename.find(term)
                        if term_index >= 0:
                            if new_filename[term_index].islower():
                                replacement = replacement[0].lower() + replacement[1:]
                            new_filename = new_filename.replace(term, replacement)

                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()

                new_content = content
                for term, replacement in sorted_terms:
                    pattern = re.compile(re.escape(term), re.IGNORECASE)

                    def replace_match(match):
                        matched_term = match.group()
                        if matched_term[0].islower():
                            return replacement[0].lower() + replacement[1:]
                        else:
                            return replacement

                    new_content = pattern.sub(replace_match, new_content)

                output_path = os.path.join(output_dir, new_filename)
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(new_content)

                print(f"Обработан: {filename} -> {new_filename}")

            except Exception as e:
                print(f"Ошибка при обработке файла {filename}: {e}")

    print(f"\nВсе файлы обработаны и сохранены в папку {output_dir}")

if __name__ == "__main__":
    replace_terms_in_files()