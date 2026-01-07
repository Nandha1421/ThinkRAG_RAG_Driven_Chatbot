"""Environment diagnostic for RAG chatbot dependencies.
Run with: python check_env.py
This prints which packages and key symbols are importable and suggests pip commands.
"""
import importlib
import sys

modules = [
    "langchain",
    "langchain_community",
    "langchain_openai",
    "langchain.chains",
    "langchain.text_splitter",
    "langchain_text_splitters",
    "langchain_community.document_loaders",
    "langchain_community.embeddings",
    "langchain_community.vectorstores",
    "faiss",
    "faiss-cpu",
    "chromadb",
    "sentence_transformers",
    "pypdf",
    "dotenv",
]

results = {}
for m in modules:
    try:
        spec = importlib.util.find_spec(m)
        results[m] = bool(spec)
    except Exception:
        results[m] = False

print("Import availability summary:")
for m, ok in results.items():
    print(f"- {m}: {'OK' if ok else 'MISSING'}")

# Try importing key classes/functions to be more specific
checks = {
    'PyPDFLoader': 'langchain_community.document_loaders',
    'RecursiveCharacterTextSplitter': 'langchain.text_splitter',
    'FAISS': 'langchain_community.vectorstores',
    'HuggingFaceEmbeddings': 'langchain_community.embeddings',
    'RetrievalQA': 'langchain.chains',
    'OpenAI (langchain_openai)': 'langchain_openai',
}

print('\nDetailed symbol imports:')
for name, mod in checks.items():
    try:
        module = importlib.import_module(mod)
        # check attribute presence heuristically
        found = False
        for attr in dir(module):
            if name.split()[0] in attr:
                found = True
                break
        print(f"- {name} from {mod}: {'OK' if found else 'module OK, symbol MAYBE MISSING'}")
    except Exception as e:
        print(f"- {name} from {mod}: IMPORT FAILED ({e})")

print('\nIf modules are missing, run one of the following inside your activated venv:')
print('\nWindows (try this first):')
print('  pip install --upgrade langchain langchain-community langchain-openai sentence-transformers pypdf python-dotenv')
print('\nIf you need FAISS on Windows and pip install fails, you can use Chroma instead:')
print('  pip install --upgrade chromadb')
print('\nAfter installing, re-run:')
print('  python check_env.py')
