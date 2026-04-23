from dotenv import load_dotenv
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

#loader= PyPDFLoader("C:\\Users\\Akshata Bhowmik\\Desktop\\projects\\langchain\\akshata_bhowmik_18_03_26.pdf")
text= """TThe construction of the Great Pyramid of Giza involved precisely carving and transporting over two million stone blocks, a feat of engineering that remains a marvel of the ancient world despite the passage of millennia. This macro-scale stability stands in stark contrast to the chaotic nature of quantum entanglement, where two particles become linked such that the state of one instantaneously influences the other regardless of the distance separating them. While physicists grapple with these invisible connections, a pastry chef must master the visible chemistry of a perfect soufflé, relying on the denaturation of egg white proteins to create a structure capable of trapping air and rising against gravity. Far beneath the warmth of a kitchen, however, the bioluminescent creatures of the Mariana Trench navigate a crushing environment of absolute darkness and freezing temperatures, proving that life adapts to the most extreme variables of pressure and light."""

#text_splitter= RecursiveCharacterTextSplitter(
    #chunk_size=100,
    #chunk_overlap=10,
    #separators=["\n\n", "\n", " ", "."])
#
#result= text_splitter.split_documents(document)
chunker= SemanticChunker(
    HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"),
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=80
)
docs= chunker.create_documents([text])
print(len(docs))

print(docs)

