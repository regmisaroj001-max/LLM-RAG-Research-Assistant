from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
reader = PdfReader("data/sample.pdf")
print("Total Pages:", len(reader.pages))


# Extracting all pages from pdf

for page in reader.pages:
    page_text = page.extract_text()


# creating splitter
RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

