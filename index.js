import express from "express";
import dotenv from "dotenv";
import { ChatGroq } from "@langchain/groq";
import fs from "fs";
import { PDFParse } from "pdf-parse";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { TaskType } from "@google/generative-ai";
//import { QdrantClient } from "@qdrant/js-client-rest";
import { QdrantVectorStore } from "@langchain/qdrant";
import {
    SystemMessage,
    HumanMessage
} from "@langchain/core/messages";




dotenv.config();
const app = express();
app.use(express.json());
 

const PORT = process.env.PORT || 6000;


// Groq LLM
const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0,
    maxTokens: undefined,
    maxRetries: 2,
    // other params...
})


const embeddings = new GoogleGenerativeAIEmbeddings({
    model: "gemini-embedding-001",
    apiKey: process.env.GOOGLE_API_KEY,
    taskType: "RETRIEVAL_DOCUMENT",
});


const vectorStore = await QdrantVectorStore.fromExistingCollection(embeddings, {
  url: process.env.QDRANT_URL,
  collectionName: "grocery-store",
});




// text extraction from the pdf file........
const upload = async () => {
    try {
        const pdfPath = "./knowledge.pdf";

        const buffer = fs.readFileSync(pdfPath);

        const pdfResult = new PDFParse({ data: buffer });

        const result = await pdfResult.getText();

        const text = result.text;

        const splitter = new RecursiveCharacterTextSplitter({
            chunkSize: 500,
            chunkOverlap: 100,
        });

        const docs = await splitter.createDocuments([text]);

        console.log("Total chunks:", docs.length);

        // Test embeddings
        const testEmbedding = await embeddings.embedQuery("Hello world");

        console.log("Embedding length:", testEmbedding.length);
        console.log("Embedding sample:", testEmbedding.slice(0, 5));

        if (!testEmbedding.length) {
            throw new Error("Embedding generation returned an empty vector");
        }

        // Upload documents
        await vectorStore.addDocuments(docs);

        console.log("Documents successfully stored in Qdrant!");

        // await pdfResult.destroy();

    } catch (error) {
        console.error("PDF Upload Error:", error);
    }
};






// AI route
app.post("/ai", async (req, res) => {
    try {
        const { input } = req.body;

        if (!input) {
            return res.status(400).json({
                success: false,
                message: "Input is required"
            });
        }

        const docs = await vectorStore.similaritySearch(input, 5);
        const context = docs.map((d) => d.pageContent).join("\n");

        const response = await llm.invoke([
    new SystemMessage(`You are a RAG AI assistant.

STRICT RULES:
- Answer ONLY from context
- Do not use outside knowledge
- If answer not found say:
  "I don't know from uploaded PDF."

Context:
${context}`),

new HumanMessage(input)
]);

console.log(response);


        // const response = await llm.invoke(input);

        return res.status(200).json({
            success: true,
            ai: response.content ?? ""
        }); 

    } catch (error) {
        console.error(error);

        return res.status(500).json({
            success: false,
            message: "Something went wrong"
        });
    }
});





// Home route
app.get("/", (req, res) => {
    return res.status(200).json({
        message: "Hello from level4"
    });
});

app.listen(PORT, () => {
    console.log(`Server is running on port ${PORT}`);
});