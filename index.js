import express from "express";
import dotenv from "dotenv";
import { ChatGroq } from "@langchain/groq";
import fs from "fs";
import { PDFParse } from "pdf-parse";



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



// text extraction from the pdf file........
const  upload = async () =>{
    const pdfPath = "./knowledge.pdf";
    const buffer = fs.readFileSync(pdfPath);
    const pdfResult = new PDFParse({data: buffer});
    const text = await pdfResult.getText();
    console.log(text);
}
upload();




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

        const response = await llm.invoke(input);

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