from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder

contextualize_question_prompt = ChatPromptTemplate.from_messages([
    ("system",(
        "Given a conversation history and the most recent user query, rewrite the query as standalone question"
        "that makes sense without relying on the previous context, Don't provide an answer-only"
        "reformulate the question if necessary ,otherwise ,return it unchanged"
        )),
    MessagesPlaceholder('chat_history'),
    ('human','{input}')
    
])


context_qa_prompt = ChatPromptTemplate.from_messages([
    ("system",(
        "You are an assistant designed to answer questions using provided context, Rely only on the retrieved"
        "information to form your response, If answer not found in the context respond with I don't know"
        "Keep your answer concise.\n\n{context}"
        )),
    MessagesPlaceholder('chat_history'),
    ('human','{input}')
    
])

PROMPT_REGISTRY = {
    "contextualize_question": contextualize_question_prompt,
    "context_qa": context_qa_prompt
}