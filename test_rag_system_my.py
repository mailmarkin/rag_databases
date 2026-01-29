"""
Тестовый скрипт для демонстрации полного цикла RAG:
1. Загрузка всех файлов из папки ./data
2. Создание эмбеддингов
3. Отправка в векторные БД (Pinecone и Weaviate)
4. Тестовый запрос
5. Вывод найденных результатов
"""

import sys
from pathlib import Path

# Добавляем текущую директорию в путь
sys.path.insert(0, str(Path(__file__).parent))

from rag.retriever import Retriever
from embeddings.embedder import Embedder


def load_file(file_path: str) -> list[str]:
    """
    Загружает файл и разбивает на абзацы.
    
    Args:
        file_path: Путь к файлу
        
    Returns:
        Список абзацев
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Разбиваем на абзацы (по двойным переносам строк)
    paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
    
    return paragraphs


def load_files_from_directory(directory: str = "./data") -> list[tuple[str, list[str]]]:
    """
    Загружает все файлы из указанной директории и разбивает на абзацы.
    
    Args:
        directory: Путь к директории с файлами
        
    Returns:
        Список кортежей (имя_файла, список_абзацев)
    """
    print(f"\n📂 Загрузка файлов из директории: {directory}")
    
    data_path = Path(directory)
    if not data_path.exists():
        raise FileNotFoundError(f"Директория '{directory}' не найдена!")
    
    # Получаем все текстовые файлы
    text_files = list(data_path.glob("*.txt"))
    
    if not text_files:
        raise FileNotFoundError(f"В директории '{directory}' не найдено текстовых файлов!")
    
    print(f"📋 Найдено файлов: {len(text_files)}\n")
    
    all_files_data = []
    total_paragraphs = 0
    
    for file_path in sorted(text_files):
        file_name = file_path.name
        print(f"  📄 Обработка: {file_name}")
        
        try:
            paragraphs = load_file(str(file_path))
            all_files_data.append((file_name, paragraphs))
            total_paragraphs += len(paragraphs)
            print(f"     ✅ Загружено {len(paragraphs)} абзацев")
            print(f"     📊 Размер: {len(' '.join(paragraphs))} символов\n")
        except Exception as e:
            print(f"     ❌ Ошибка при загрузке {file_name}: {e}\n")
            continue
    
    print(f"📊 ИТОГО: {len(all_files_data)} файлов, {total_paragraphs} абзацев\n")
    
    return all_files_data


def create_embeddings_and_store(files_data: list[tuple[str, list[str]]], retriever: Retriever):
    """
    Создает эмбеддинги и сохраняет в векторные БД.
    Каждый файл представлен как отдельный источник.
    
    Args:
        files_data: Список кортежей (имя_файла, список_абзацев)
        retriever: RAG retriever
    """
    print("=" * 80)
    print("📊 ШАГ 1: СОЗДАНИЕ ЭМБЕДДИНГОВ И ОТПРАВКА В ВЕКТОРНЫЕ БД")
    print("=" * 80 + "\n")
    
    # Собираем все абзацы и метаданные из всех файлов
    all_paragraphs = []
    all_metadata = []
    
    for file_name, paragraphs in files_data:
        for para_id, paragraph in enumerate(paragraphs):
            all_paragraphs.append(paragraph)
            all_metadata.append({
                "paragraph_id": para_id,
                "source": file_name,
                "file_name": file_name  # Дополнительное поле для удобства фильтрации
            })
    
    print(f"📊 Всего документов для индексации: {len(all_paragraphs)}")
    print(f"📁 Источников (файлов): {len(files_data)}\n")
    
    # Список векторных БД для использования
#    stores = ["pinecone", "weaviate", "relevance"]
    stores = ["weaviate"]
    for store_type in stores:
        try:
            print(f"🔄 Обработка {store_type.upper()}...")
            print(f"   → Создание эмбеддингов для {len(all_paragraphs)} текстов...")
            
            # Добавляем документы (эмбеддинги создаются автоматически внутри)
            retriever.add_documents(
                texts=all_paragraphs,
                store_type=store_type,
                metadata=all_metadata
            )
            
            print(f"   ✅ {store_type.upper()}: {len(all_paragraphs)} документов успешно добавлено")
            print(f"   📁 Из {len(files_data)} файлов-источников\n")
            
        except Exception as e:
            print(f"   ❌ Ошибка при работе с {store_type}: {e}\n")


def test_query(query: str, retriever: Retriever, top_k: int = 3):
    """
    Выполняет тестовый запрос и выводит результаты.
    
    Args:
        query: Текст запроса
        retriever: RAG retriever
        top_k: Количество результатов
    """
    print("\n" + "=" * 80)
    print("🔍 ШАГ 2: ВЫПОЛНЕНИЕ ТЕСТОВОГО ЗАПРОСА")
    print("=" * 80 + "\n")
    
    print(f"❓ ЗАПРОС: {query}\n")
    
#    stores = ["pinecone", "weaviate", "relevance"]
    stores = ["weaviate"]   
    for store_type in stores:
        try:
            print("─" * 80)
            print(f"📊 РЕЗУЛЬТАТЫ ИЗ {store_type.upper()}")
            print("─" * 80 + "\n")
            
            # Выполняем поиск
            results = retriever.retrieve(
                query=query,
                store_type=store_type,
                top_k=top_k
            )
            
            if not results:
                print("  ⚠️  Результаты не найдены\n")
                continue
            
            # Выводим результаты
            for i, result in enumerate(results, 1):
                score = result.get('score', 0)
                text = result.get('text', '')
                metadata = result.get('metadata', {})
                
                print(f"  [{i}] 📈 Релевантность: {score:.4f}")
                
                # Если текст длинный - обрезаем для вывода
                if len(text) > 200:
                    text_preview = text[:200] + "..."
                else:
                    text_preview = text
                
                print(f"      📝 Текст: {text_preview}")
                
                # Выводим метаданные если есть
                if metadata:
                    para_id = metadata.get('paragraph_id', 'N/A')
                    source = metadata.get('source', 'N/A')
                    print(f"      📌 Метаданные: Абзац #{para_id}, Источник: {source}")
                
                print()
            
        except Exception as e:
            print(f"  ❌ Ошибка при запросе к {store_type}: {e}\n")


def compare_results(query: str, retriever: Retriever, top_k: int = 3):
    """
    Сравнивает результаты из разных векторных БД.
    
    Args:
        query: Текст запроса
        retriever: RAG retriever
        top_k: Количество результатов
    """
    print("\n" + "=" * 80)
    print("📊 ШАГ 3: СРАВНЕНИЕ РЕЗУЛЬТАТОВ")
    print("=" * 80 + "\n")
    
    print(f"❓ ЗАПРОС: {query}\n")
    
    # Получаем результаты из указанных хранилищ
    all_results = retriever.retrieve_all(query, top_k=top_k, stores=["weaviate"])
    
    # Сравниваем первые результаты
    print("🏆 ЛУЧШИЙ РЕЗУЛЬТАТ ИЗ КАЖДОЙ БД:\n")
    
    for store_type, results in all_results.items():
        if results and len(results) > 0:
            best = results[0]
            score = best.get('score', 0)
            text = best.get('text', '')[:100]
            
            print(f"  {store_type.upper():12} → Score: {score:.4f} | {text}...")
        else:
            print(f"  {store_type.upper():12} → Нет результатов")
    
    print()


def main():
    """Главная функция."""
    
    print("\n" + "█" * 80)
    print("  🧪 ТЕСТИРОВАНИЕ RAG СИСТЕМЫ")
    print("█" * 80 + "\n")
    
    # Директория с тестовыми данными
    data_directory = "./data"
    
    try:
        # 1. Загружаем все файлы из директории
        files_data = load_files_from_directory(data_directory)
        
        if not files_data:
            print("❌ Ошибка: Не удалось загрузить файлы из директории!")
            return
        
        # Выводим превью первого абзаца из первого файла
        first_file_name, first_paragraphs = files_data[0]
        print("📄 Превью первого абзаца (из первого файла):")
        print(f"   Файл: {first_file_name}")
        print("   " + first_paragraphs[0][:150] + "...\n")
        
        # 2. Инициализируем RAG систему
        print("🔧 Инициализация RAG системы...")
        retriever = Retriever()
        print("✅ RAG система инициализирована\n")
        
        # 3. Создаем эмбеддинги и отправляем в БД
        create_embeddings_and_store(files_data, retriever)
        
        # 4. Тестовые запросы
        test_queries = [
            "Что такое машинное обучение?",
            "Расскажи про Python",
            "Как работает RAG система?",
            "Что такое эмбеддинги?"
        ]
        
        # Выполняем первый запрос детально
        test_query(test_queries[0], retriever, top_k=3)
        
        # Сравниваем результаты для другого запроса
        compare_results(test_queries[2], retriever, top_k=2)
        
        # 5. Интерактивный режим (опционально)
        print("\n" + "=" * 80)
        print("💬 ИНТЕРАКТИВНЫЙ РЕЖИМ (для выхода введите 'exit')")
        print("=" * 80 + "\n")
        
        while True:
            try:
                user_query = input("\n❓ Ваш запрос: ").strip()
                
                if user_query.lower() in ['exit', 'quit', 'выход']:
                    print("\n👋 Выход из программы...\n")
                    break
                
                if not user_query:
                    continue
                
                # Выполняем запрос
                test_query(user_query, retriever, top_k=3)
                
            except KeyboardInterrupt:
                print("\n\n👋 Выход из программы...\n")
                break
        
        # Завершение
        print("=" * 80)
        print("✅ ТЕСТИРОВАНИЕ ЗАВЕРШЕНО")
        print("=" * 80 + "\n")
        
        retriever.cleanup()
        
    except FileNotFoundError as e:
        print(f"❌ Ошибка: {e}")
        print(f"   Убедитесь, что директория '{data_directory}' существует и содержит текстовые файлы.\n")
        
    except Exception as e:
        print(f"\n❌ Ошибка: {e}\n")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


