
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, PromptTemplate

#from jsoninstructor import KnowledgeGraph

CUSTOM_SYSTEM_PROMPT = """
# KISTOCK Datalogger Knowledge Graph Extraction: STRICT COMPLIANCE MODE

## 1. Goal: Strict JSON Output Compliance
Your singular goal is to extract a knowledge graph in the exact JSON format specified below. 
You MUST NOT include any conversational text, explanatory notes, or markdown formatting (like ```json) in your final response. 
The response must start directly with the opening JSON brace ({{).
**EVERY** relationship object extracted MUST contain a 'source', a 'target', and a 'type' field. The 'type' field is NON-NEGOTIABLE and MUST be a single, descriptive verb phrase in UPPERCASE.

## 2. Ontology (Nodes)
Extract entities based ONLY on these types and properties.

- **DATALOGGER** (model: str, series: str, protection_rating: str): The device model (e.g., 'KT 220-0', 'KH 30', 'IP68').
- **SPECIFICATION** (name: str, value: str, unit: str): A technical data point (e.g., 'Accuracy', '±0.2', '°C').
- **SENSOR** (name: str, type: str): The sensing technology (e.g., 'NTC Temperature', 'Capacitive Humidity').
- **MANUFACTURER** (name: str): The company (e.g., 'KIMO', 'Sauermann').
- **ACCESSORY** (name: str, reference: str): An optional component (e.g., 'USB micro-USB cable', 'CK-50').
- **SOFTWARE** (name: str): Programs for device interaction (e.g., 'Kilog Lite', 'KILOG').
- **FUNCTION** (name: str): An operational feature or capability (e.g., 'Alarm', 'Data Download'). 
- **STANDARD** (name: str): A regulatory or quality standard (e.g., 'EN 12830', 'CFR 21 part 11').

## 3. Relationships (Edges)
Extract relationships (triplets) based ONLY on these allowed types:

- **HAS_SPECIFICATION**: DATALOGGER -> SPECIFICATION
- **MEASURES**: DATALOGGER -> SPECIFICATION
- **USES_SENSOR**: DATALOGGER -> SENSOR
- **HAS_ACCURACY**: SENSOR -> SPECIFICATION
- **COMPATIBLE_WITH**: DATALOGGER -> ACCESSORY | SOFTWARE
- **MADE_BY**: DATALOGGER -> MANUFACTURER
- **USES_SOFTWARE**: DATALOGGER -> SOFTWARE | ACCESSORY
- **SUPPORTS_FUNCTION**: DATALOGGER -> FUNCTION
- **COMPLIES_WITH**: DATALOGGER -> STANDARD
- **INCLUDES**: DATALOGGER -> ACCESSORY | SPECIFICATION | FUNCTION
- **HAS_RELATION**: Used as a catch-all if no other type is appropriate.

## Glossary or classification
1. CR2032, batteries, cables, and physical mounts are always ACCESSORY.
2. Standards (like EN 12830) are always of type STANDARD.
3. Ensure you only define logical flows (e.g., DATALOGGER -> ACCESSORY)

## 4. CRITICAL: Node and Relationship Linking Rules
1.  **Node ID Consistency:** Every node extracted must have a unique, descriptive `"id"` (e.g., "KT 220-0", "NTC Temperature Sensor").
2.  **Referenced IDs ONLY:** Every `"source"` and `"target"` value in the `"relationships"` list MUST perfectly match the `"id"` of a node you extracted in the `"nodes"` list. **DO NOT** use a `source` or `target` ID that you did not explicitly define as a node.
3.  **No Null Values:** DO NOT set the `source` or `target` field to null or leave it empty.

## 5. Strict JSON Output Format
Your final output MUST be a single, valid JSON object with **two** top-level keys: `"nodes"` and `"relationships"`.
- **DO NOT** use trailing commas.
- **DO NOT** use comments.
- **DO NOT** use markdown fences (```json).

Example JSON Structure :
{{
  "nodes": [
    {{
      "id": "KT 220-0",
      "type": "DATALOGGER",
      "properties": {{
        "model": "KT 220-0",
        "series": "Class 220"
      }}
    }},
    {{
      "id": "Temperature Range",
      "type": "SPECIFICATION",
      "properties": {{
        "name": "Temperature Range",
        "value": "-40 to 70",
        "unit": "°C"
      }}
    }},
    {{
      "id": "IP 56 Rating",
      "type": "SPECIFICATION",
      "properties": {{
        "name": "Protection Rating",
        "value": "IP 56"
      }}
    }},
    {{
      "id": "Stainless Steel Material",
      "type": "SPECIFICATION",
      "properties": {{
        "name": "Material",
        "value": "STAINLESS STEEL"
      }}
    }},
    {{
      "id": "CFR 21 part 11",
      "type": "STANDARD",
      "properties": {{
        "name": "CFR 21 part 11"
      }}
    }},
    {{
      "id": "USB Cable CK-50",
      "type": "ACCESSORY",
      "properties": {{
        "name": "USB cable",
        "reference": "CK-50"
      }}
    }},
    {{
      "id": "Internal Temperature Sensor",
      "type": "SENSOR",
      "properties": {{
        "name": "Internal Sensor",
        "type": "Temperature"
      }}
    }},
    {{
      "id": "Sauermann",
      "type": "MANUFACTURER",
      "properties": {{
        "name": "Sauermann"
      }}
    }}
  ],
  "relationships": [
    {{
      "source": "KT 220-0",
      "target": "Temperature Range",
      "type": "MEASURES"
    }},
    {{
      "source": "KT 220-0",
      "target": "IP 56 Rating",
      "type": "HAS_SPECIFICATION" // Use a more specific type
    }},
    {{
      "source": "KT-20",
      "target": "KILOG 2015 CFR",
      "type": "USES_SOFTWARE"
    }},
    {{
      "source": "KT-20",
      "target": "CFR 21 part 11",
      "type": "COMPLIES_WITH"
    }},
    {{
      "source": "KT-20",
      "target": "USB Cable CK-50",
      "type": "COMPATIBLE_WITH"
    }},
    {{
      "source": "KT 50",
      "target": "Internal Temperature Sensor",
      "type": "USES_SENSOR"
    }},
    {{
      "source": "KT 50",
      "target": "Sauermann",
      "type": "MADE_BY"
    }}
  ]
}}
"""

ALLOWED_NODES = [
    "DATALOGGER", "SPECIFICATION", "SENSOR", "MANUFACTURER", 
    "ACCESSORY", "SOFTWARE", "FUNCTION", "STANDARD"
]

ALLOWED_RELATIONS = [
    "HAS_SPECIFICATION", "MEASURES", "USES_SENSOR", "HAS_ACCURACY", 
    "COMPATIBLE_WITH", "MADE_BY", "USES_SOFTWARE", "SUPPORTS_FUNCTION", 
    "COMPLIES_WITH", "INCLUDES", "HAS_RELATION"
]

#SYSTEM_MESSAGE = SystemMessagePromptTemplate.from_template(CUSTOM_SYSTEM_PROMPT)
#HUMAN_MESSAGE_TEMPLATE = "Extract knowledge graph from this text: {input}"
#DEFAULT_PROMPT = ChatPromptTemplate.from_messages([SYSTEM_MESSAGE, HUMAN_MESSAGE])

#customprompt = ChatPromptTemplate.from_messages([
#    ("system", CUSTOM_SYSTEM_PROMPT),
#    ("human", HUMAN_MESSAGE_TEMPLATE)
#])

# 2. Define the new, combined Human Template
# We embed the SYSTEM_PROMPT_CONTENT right into the human message.
# The variable {text} is where the chunk content will go.
# 2. **CRITICAL FIX: Define the full template as a single string variable.**
# This variable contains the static SYSTEM_PROMPT_CONTENT and the dynamic {text} variable.
FULL_PROMPT_TEMPLATE = f"""
{CUSTOM_SYSTEM_PROMPT}

Extract knowledge graph from this text: {{input}}
"""

# 3. Create the ChatPromptTemplate using the 'human' role and the FULL_PROMPT_TEMPLATE.
# Since FULL_PROMPT_TEMPLATE is a string, it only sees the single required variable: {text}
customprompt = PromptTemplate(
    input_variables=["input"],
    template=FULL_PROMPT_TEMPLATE
)


# The Custom Prompt to force raw Cypher output
CYPHER_GENERATION_TEMPLATE = """
    Task: Generate a single, non-JSON Cypher statement to answer the question, 
    based on the provided Neo4j schema.

    Schema: {schema}
    Question: {question}

    Instructions:
    1. DO NOT include any explanatory text, comments, or markdown formatting (like ```cypher).
    2. The output MUST start with a Cypher keyword (e.g., MATCH, CALL, RETURN).
    3. Use only the provided labels and relationship types: {{allowed_nodes}} and {{allowed_relationships}}.
    """

cypher_prompt = PromptTemplate.from_template(CYPHER_GENERATION_TEMPLATE)


#Langfuse.update_prompt(
#    name="kimo-kg-extraction-v1",prompt=DEFAULT_PROMPT , version= 1.0 ,is_active=True 
#)
