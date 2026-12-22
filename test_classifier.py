from src.classifier import load_model, save_model, train_and_evaluate

train_texts = [
    "ሰላም ኢትዮጵያ።",
    "አዲስ አበባ የኢትዮጵያ ዋና ከተማ ነች።",
    "ትምህርት ለሁሉም ሰው አስፈላጊ ነው።",
    "Akkam biyya Oromiyaa!",
    "Barattoonni yuunivarsiitii keessatti baratu.",
    "Nagaan keessan haa ta'u.",
    "Hello Ethiopia, welcome to Addis Ababa.",
    "Software engineering students build systems.",
    "Machine learning models learn from data.",
]
train_labels = [
    "amharic", "amharic", "amharic",
    "oromo", "oromo", "oromo",
    "english", "english", "english",
]

test_texts = [
    "ሰላም ለሁሉም።",
    "Barattoota Jimma University",
    "This system processes text.",
]
test_labels = ["amharic", "oromo", "english"]

model, metrics = train_and_evaluate(train_texts, train_labels, test_texts, test_labels)
print("Accuracy:", metrics["accuracy"])
print("Predictions:", metrics["predictions"])
print(metrics["report"])

saved_path = save_model(model, "models/lang_clf.pkl")
reloaded = load_model(saved_path)
print("Reloaded prediction:", reloaded.predict(["Akkam ooltan?"])[0])