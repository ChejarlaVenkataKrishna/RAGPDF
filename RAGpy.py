

import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone

load_dotenv()

OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY=os.getenv("PINECONE_API_KEY")

PDF_PATH="D:\RESUME DA_DS\ASESH KUMAR.pdf"

if not OPENAI_API_KEY:
  raise RuntimeError("OpenAI API key not found")
if not PINECONE_API_KEY:
  raise RuntimeError("Pinecone API key not found")

# Documents Loader
loader=PyPDFLoader(PDF_PATH)
row_docs=loader.load()
print(f"loaded {len(row_docs)}pages from pdf")

#Textsplitter 
splitter=RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=200,

)

docs=splitter.split_documents(row_docs)
print(f"created {len(docs)}chunks.")

#pinecone 
pc=Pinecone(api_key=PINECONE_API_KEY)

#embedding
embeddings=OpenAIEmbeddings()

PINECONE_INDEX_NAME="test"

#vector_store
vector_store = PineconeVectorStore.from_documents(
    documents=docs,
    embedding=embeddings,
    index_name=PINECONE_INDEX_NAME,
)

print("✅ Pinecone upsert completed")


#retriever
retriever=vector_store.as_retriever(search_Kwargs={"k":4})


#prompt
prompt_template="""

you are a helpful assistant.use the CONTEXT to answer the questions.
if the answer is not in context, say "i don't know-not in context."

CONTEXT:
{context}

QUESTION:
{question}

Answer in simple words:
"""

prompt=PromptTemplate(
    template=prompt_template,
    input_variables=["context","question"]
)

llm=ChatOpenAI(model="gpt-4o-mini",temperature=0)

def answer_query(query:str):
  retrieved_docs=retriever.invoke(query)

  context="\n\n---\n\n".join([d.page_content for d in retrieved_docs])

  final_prompt=prompt.format(
      context=context,
      question=query,
  )
  return llm.invoke(final_prompt)


if __name__ == '__main__':
  print("\nRAG system is ready! ask question (type 'exit' to quit):\n")

  while True:
    user_q=input("you:")

    if user_q.lower().strip() in ["exit","quit","bye"]:
      print("goodbye")
      break

    try:
      answer=answer_query(user_q)
      print("\nassistant:\n",answer.content,"\n")
    except Exception as e:
      print("Error while answering:",e)
