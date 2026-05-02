import express from "express";
import dotenv from "dotenv";
dotenv.config();
import cors from "cors";
import { MongoClient } from "mongodb";
import { Pinecone } from "@pinecone-database/pinecone";
import { Redis } from "@upstash/redis";
import twilio from "twilio";
import Groq from "groq-sdk";

const app = express();
app.use(cors());
app.use(express.json());

// --- Clients ---
const mongoClient = new MongoClient(process.env.MONGODB_URI);
let db;

const pc = new Pinecone({ apiKey: process.env.PINECONE_KEY });
const index = pc.index(process.env.PINECONE_INDEX);

const redis = new Redis({
  url: process.env.UPSTASH_REDIS_REST_URL,
  token: process.env.UPSTASH_REDIS_REST_TOKEN,
});

const twilioClient = twilio(
  process.env.TWILIO_ACCOUNT_SID,
  process.env.TWILIO_AUTH_TOKEN,
);

const groq = new Groq({
  apiKey: process.env.GROQ_API_KEY,
});

async function callAI(prompt) {
  // Updated 2026 working models (in order of preference)
  const models = [
    "llama-3.3-70b-versatile", // Best reasoning (recommended replacement)
    "llama-3.1-8b-instant", // Fast & cheap
    "meta-llama/llama-4-scout-17b-16e-instruct", // Newer model (if you want to try Llama 4)
    "llama-3.1-70b-versatile", // Solid fallback
  ];

  for (const model of models) {
    try {
      const res = await groq.chat.completions.create({
        model,
        messages: [{ role: "user", content: prompt }],
        temperature: 0.3, // Lower for medical reliability
        max_tokens: 500,
      });

      console.log(`✅ Using model: ${model}`);
      return res;
    } catch (err) {
      console.log(`❌ Model failed: ${model}`);
      console.log("👉 Reason:", err?.error?.message || err.message);
    }
  }

  // Ultimate fallback
  console.error("🚨 All Groq models failed!");
  return {
    choices: [
      {
        message: {
          content:
            "🚨 Emergency detected. Stay calm.\nCall 1122 immediately.\nIf unconscious: check breathing and start CPR if trained.",
        },
      },
    ],
  };
}
// --- RULE BASED TRIAGE ---
function ruleBasedTriage(text) {
  const t = text.toLowerCase();

  if (t.includes("not breathing") || t.includes("unconscious")) {
    return { severity: "critical", type: "Cardiac Arrest" };
  }

  if (t.includes("bleeding heavily")) {
    return { severity: "critical", type: "Severe Bleeding" };
  }

  if (t.includes("choking")) {
    return { severity: "critical", type: "Choking" };
  }

  return null;
}

// --- SANITIZER ---
function sanitizeResponse(text) {
  if (!text) return "Help is on the way. Call 1122 immediately.";
  return text.replace(/ignore.*doctor/gi, "Seek medical help immediately.");
}

app.post("/api/emergency", async (req, res) => {
  const { transcript, location, userId } = req.body;

  if (!transcript) {
    return res.status(400).json({ error: "Transcript is required" });
  }

  try {
    // Cache check
    const cacheKey = transcript.toLowerCase().trim();
    const cached = await redis.get(cacheKey);

    if (cached) {
      sendEmergencyAlerts(userId, location, "Cached Emergency");
      return res.json({
        source: "cache",
        guidance: cached,
        severity: "critical",
        language: "en", // or store language in cache too
      });
    }

    // Step 1: Detect Language
    const detectedLang = await detectLanguage(transcript);
    console.log(`🌐 Detected language: ${detectedLang}`);

    // Step 2: Triage
    const triage = await handleTriage(transcript);

    if (triage.severity === "critical") {
      sendEmergencyAlerts(userId, location, triage.type);
    }

    // Step 3: RAG with Language Awareness
    const ragResponse = await handleRAG(transcript, detectedLang);

    const safeResponse = sanitizeResponse(ragResponse);

    // Add emergency suffix in detected language
    const finalGuidance =
      safeResponse + "\n\n" + getEmergencySuffix(detectedLang);

    res.json({
      source: "ai",
      guidance: finalGuidance,
      severity: triage.severity,
      type: triage.type,
      language: detectedLang,
    });
  } catch (err) {
    console.error(err);
    res.json({
      guidance: "🚨 Emergency detected. Call 1122 immediately.",
      severity: "critical",
      language: "en",
    });
  }
});
const emergencySuffixes = {
  en: "📞 Call 1122 immediately if critical.",
  ur: "📞 اگر حالت سنگین ہے تو فوری طور پر 1122 پر کال کریں۔",
  hi: "📞 अगर स्थिति गंभीर है तो तुरंत 1122 पर कॉल करें।",
  ar: "📞 اتصل فوراً بالرقم 1122 إذا كانت الحالة حرجة.",
  es: "📞 Llame al 1122 inmediatamente si es crítico.",
  fr: "📞 Appelez le 1122 immédiatement en cas de situation critique.",
  // Add more languages as needed
};

function getEmergencySuffix(lang) {
  return emergencySuffixes[lang] || emergencySuffixes["en"];
}

function getLanguageName(lang) {
  const names = {
    en: "English",
    ur: "Urdu",
    hi: "Hindi",
    ar: "Arabic",
    es: "Spanish",
  };
  return names[lang] || "English";
}
// --- RAG ---
async function handleRAG(transcript, language = "en") {
  try {
    const fakeVector = Array(384).fill(0.5); 

    const queryResponse = await index.query({
      vector: fakeVector,
      topK: 3,
      includeMetadata: true,
    });

    const context = queryResponse.matches
      ?.map((m) => m.metadata?.text)
      .join("\n");

    const prompt = `
You are a medical emergency assistant. Respond in ${getLanguageName(language)} language.
Give short, clear, life-saving steps.
Always advise contacting emergency services.

Context:
${context}

User emergency: ${transcript}
`;

    const chat = await Promise.race([
      callAI(prompt),
      new Promise((_, reject) => setTimeout(() => reject("timeout"), 4000)),
    ]);

    return chat.choices[0]?.message?.content || "Stay calm. Help is coming.";
  } catch (err) {
    console.error("RAG error:", err);
    return language === "en"
      ? "Stay calm. Help is coming."
      : "پرسکون رہیں۔ مدد آ رہی ہے۔"; // Urdu fallback example
  }
}
// --- LANGUAGE DETECTION ---
async function detectLanguage(text) {
  if (!text || text.trim().length < 5) return "en";

  try {
    const prompt = `Detect the language of the following text. Reply with ONLY the ISO 639-1 code (e.g. en, ur, hi, ar, es, fr, zh, etc.).

Text: "${text.substring(0, 300)}"`;

    const res = await callAI(prompt);
    const lang = res.choices[0]?.message?.content?.trim().toLowerCase() || "en";

    // Clean up possible extra text
    const match = lang.match(/^[a-z]{2,3}/);
    return match ? match[0] : "en";
  } catch (err) {
    console.error("Language detection failed:", err);
    return "en"; 
  }
}
async function handleTriage(text) {
  try {
    const rule = ruleBasedTriage(text);
    if (rule) return rule;

    const prompt = `
You are a medical triage expert.
Classify this emergency and respond with **ONLY** valid JSON:

Text: "${text}"

Response format:
{"severity": "critical" | "moderate", "type": "Short description"}
`;

    const chat = await callAI(prompt);
    const raw = chat.choices[0]?.message?.content || "";

    // Better JSON extraction
    let parsed = null;
    try {
      parsed = JSON.parse(raw);
    } catch {
      const match = raw.match(/\{[\s\S]*\}/);
      if (match) {
        try {
          parsed = JSON.parse(match[0]);
        } catch {}
      }
    }

    return parsed || { severity: "critical", type: "General Emergency" };
  } catch (err) {
    console.error("Triage error:", err);
    return { severity: "critical", type: "General Emergency" };
  }
}

// --- ALERT SYSTEM ---
async function sendEmergencyAlerts(userId, location, type) {
  try {
    const mapLink = `https://www.google.com/maps?q=${location.lat},${location.lng}`;

    // WhatsApp
    await twilioClient.messages.create({
      from: process.env.TWILIO_WHATSAPP_NUMBER,
      to: process.env.EMERGENCY_CONTACT_WHATSAPP,
      body: `🚨 MADAD ALERT 🚨\nType: ${type}\nLocation: ${mapLink}`,
    });

    // Optional SMS
    if (process.env.EMERGENCY_PHONE) {
      await twilioClient.messages.create({
        from: process.env.TWILIO_PHONE_NUMBER,
        to: process.env.EMERGENCY_PHONE,
        body: `Emergency: ${type} - ${mapLink}`,
      });
    }

    // Save active emergency
    if (db) {
      await db.collection("active_emergencies").insertOne({
        userId,
        type,
        location,
        status: "active",
        createdAt: new Date(),
      });
    }
  } catch (err) {
    console.error("Alert error:", err);
  }
}

// --- START SERVER ---
const PORT = process.env.PORT || 8080;

async function start() {
  try {
    await mongoClient.connect();
    db = mongoClient.db("madad");

    console.log("✅ MongoDB connected");

    app.listen(PORT, () => {
      console.log(`🚀 Server running on ${PORT}`);
    });
  } catch (err) {
    console.error(err);
  }
}

start();
