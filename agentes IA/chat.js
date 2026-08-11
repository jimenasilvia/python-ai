import { GoogleGenAI } from "@google/genai";
import { clinicInfo } from "./clinic-info.js";

const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY,
   
});

export default async function handler(req, res) {

    if (req.method !== "POST") {
        return res.status(405).json({
            error: "Método no permitido"
        });
    }

    try {

        const { mensaje } = req.body;

        if (!mensaje) {
            return res.status(400).json({
                error: "El mensaje es obligatorio."
            });
        }
     /*   const prompt = `
${clinicInfo}

PREGUNTA DEL PACIENTE:
${mensaje}

Responde de manera breve, clara y natural.
`;*/
const prompt = `
Eres el asistente virtual de la clínica.

Información de la clínica:
${JSON.stringify(clinicInfo, null, 2)}

Pregunta del paciente:
${mensaje}

Responde usando únicamente la información proporcionada.
`;
/*const informacion = await obtenerDatosDeGoogleSheets();

const prompt = `
Eres el asistente virtual de Clínica XYZ.

INFORMACIÓN ACTUAL DE LA CLÍNICA:
${informacion}

REGLAS:
- Utiliza únicamente la información proporcionada.
- Las sedes son ubicaciones permanentes.
- Las campañas son jornadas temporales.
- No inventes fechas, horarios, precios ni servicios.
- Si no encuentras la información, dilo claramente.

PREGUNTA DEL PACIENTE:
${mensaje}
`;*/
        const response = await ai.models.generateContent({
            model: "gemini-3.5-flash",//"gemini-2.5-flash",
            contents: prompt,//contents: mensaje,
        });

        return res.status(200).json({
            respuesta: response.text,
        });

    } catch (error) {

        console.error(error);

        return res.status(500).json({
            error: "Error al comunicarse con Gemini."
        });
    }
}