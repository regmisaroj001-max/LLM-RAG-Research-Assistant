from pypdf import PdfReader
reader = PdfReader("data/sample.pdf")
print("Total Pages:", len(reader.pages))


# Extracting the first page texts

first_page=reader.pages[0]
text=first_page.extract_text()
print("\nfirst page text:\n")
print(text)