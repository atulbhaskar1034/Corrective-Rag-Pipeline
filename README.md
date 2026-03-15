# Corrective RAG Pipeline

This repository implements a **Corrective Retrieval-Augmented Generation (CRAG)** pipeline built with [LangChain](https://python.langchain.com/) and [LangGraph](https://python.langchain.com/docs/langgraph). The concept behind Corrective RAG is to not only retrieve documents from an internal knowledge base but also evaluate their relevance to a user query. Depending on the evaluation score, the system dynamically decides whether to use the retrieved context, fetch additional context from the web, or refine the results.

This approach ensures the generated answers are accurate, grounded in reliable context, and resilient to poor local retrieval.

## System Architecture & Flow

<img width="886" height="618" alt="Image" src="https://github.com/user-attachments/assets/cf76d867-9c31-4a17-939c-84d02ff368ab" />

<img width="433" height="737" alt="Image" src="https://github.com/user-attachments/assets/55a8cab4-d18f-4f7a-be78-b2e54ba7cede" />

The entire workflow is modeled as a state machine using `langgraph.graph.StateGraph`. The pipeline transitions through multiple nodes as outlined below:

### 1. Retrieval Node (`retrieve`)
- Extracts the user query.
- Queries a local FAISS vector store generated from PDFs (`./documents/`).
- Uses **OpenAI Embeddings** (`text-embedding-3-large`) for dense semantic search.
- Retrieves the top `k=4` relevant chunks.

### 2. Evaluator Node (`eval_each_doc`)
- Acts as a strict relevance judge.
- Employs a Language Model (LLM, like GPT-4o-mini) with structured output to rate each retrieved chunk with a relevance score between `0.0` and `1.0`.
- **Upper Threshold (`UPPER_TH = 0.7`)** and **Lower Threshold (`LOWER_TH = 0.3`)** are used to classify relevance:
  - **CORRECT:** At least one document scores `> 0.7`.
  - **INCORRECT:** All documents score `< 0.3`.
  - **AMBIGUOUS:** Neither of the above conditions is met (i.e., scores fall in between or no clear high/low consensus).

### 3. Routing Layer
Depending on the verdict from the Evaluator:
- **If CORRECT:** Proceeds directly to the `refine` node.
- **If INCORRECT or AMBIGUOUS:** Diverted to `rewrite_query` to fetch supplementary information from the web.

### 4. Query Rewriter Node (`rewrite_query`)
- Transforms the user's conversational query into an optimized web search query (a short string of keywords).
- Employs an LLM to generate optimal search terms, factoring in hints like recency requirements.

### 5. Web Search Node (`web_search`)
- Utilizes the [Tavily Search API](https://tavily.com/) to perform real-time internet searches using the optimized query generated in the previous step.
- Converts the search snippets into `Document` objects and adds them to the state's `web_docs` list.

### 6. Refinement Node (`refine` / Sentential Decomposer)
- Gathers the context to be used for the final generation:
  - For **CORRECT**: Uses local retrieved docs.
  - For **INCORRECT**: Uses web search docs only.
  - For **AMBIGUOUS**: Concatenates both local and web search docs.
- **Decomposer:** Breaks the aggregated text into individual sentences.
- **Filter (LLM Judge):** Evaluates every single sentence and strictly removes those that do not directly help answer the question. This step is crucial for noise reduction and improving LLM focus.
- Produces the filtered and condensed `refined_context`.

### 7. Generator Node (`generate`)
- Takes the user's initial question and the `refined_context`.
- Generates the final natural language answer adhering to strict systemic instructions ("Answer ONLY using the provided context").

## How to Run

1. **Install Dependencies**
   Make sure to install all the latest python packages including `langchain-core`, `langgraph`, `pydantic`, `faiss-cpu`, `langchain-openai`, and `langchain-tavily`.
   ```bash
   pip install -U pydantic langchain-community langchain-openai langchain-text-splitters langchain-core langgraph python-dotenv faiss-cpu pypdf langchain-tavily
   ```

2. **Environment Setup**
   The project requires API keys to be configured in a `.env` file at the root.

   Create a `.env` file containing:
   ```env
   OPENAI_API_KEY="your_openai_api_key_here"
   TAVILY_API_KEY="your_tavily_api_key_here"

   # Optional LangSmith tracing:
   LANGCHAIN_TRACING_V2="true"
   LANGCHAIN_API_KEY="your_langchain_api_key_here"
   LANGCHAIN_PROJECT="Corrective-RAG"
   ```

3. **Run the Notebook**
   Open `corrective_rag.ipynb` in a Jupyter environment. The code creates a local memory store for PDFs inside `./documents/`. Simply invoke the compiled `app` with your question, for example:

   ```python
   res = app.invoke({
       "question": "Batch normalization vs layer normalization",
       # ... other state fields initialized to empty
   })
   print(res["answer"])
   ```

## Dependencies Highlights
- **LangChain & LangGraph**: AI orchestration, chaining, and state machine creation.
- **FAISS**: Local dense vector indexing and retrieval.
- **Tavily**: Web search refinement.
- **OpenAI**: Embeddings and structural language capabilities.
