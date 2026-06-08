import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from retrieval.vector_store import vector_store

DOCUMENTS = [
    "Newton's First Law: An object at rest stays at rest, and an object in motion stays in motion unless acted upon by an external force.",
    "Newton's Second Law: Force equals mass times acceleration (F = ma). A larger force produces greater acceleration.",
    "Newton's Third Law: For every action there is an equal and opposite reaction.",
    "Photosynthesis is the process by which green plants use sunlight, water, and carbon dioxide to produce glucose and oxygen.",
    "Chlorophyll is the green pigment in plants that absorbs light energy, primarily in the red and blue wavelengths.",
    "The mitochondria is the powerhouse of the cell, generating ATP through cellular respiration.",
    "DNA carries genetic information in sequences of nucleotides: adenine, thymine, guanine, and cytosine.",
    "Gravity is a fundamental force of attraction between objects with mass. On Earth, g ≈ 9.8 m/s².",
    "Kinetic energy is the energy an object possesses due to its motion: KE = ½mv².",
    "Potential energy is stored energy based on position or state. Gravitational PE = mgh.",
]

METADATA = [{"source": "physics", "topic": "Newton's Laws"}] * 3 + \
            [{"source": "biology", "topic": "Photosynthesis"}] * 2 + \
            [{"source": "biology", "topic": "Cell Biology"}] * 2 + \
            [{"source": "biology", "topic": "Genetics"}] * 1 + \
            [{"source": "physics", "topic": "Energy"}] * 3

if __name__ == "__main__":
    vector_store.add_documents(DOCUMENTS, METADATA)
    print(f"Seeded {len(DOCUMENTS)} documents into FAISS index.")
