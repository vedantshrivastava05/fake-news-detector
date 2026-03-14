import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ============================================================
# 1. Build a large synthetic dataset of Real and Fake Headlines
# ============================================================
print("Generating comprehensive news dataset...")

real_news = [
    "President signs new bipartisan infrastructure bill into law",
    "Federal Reserve announces quarter-point interest rate hike amid inflation concerns",
    "NASA successfully launches Artemis II mission to the moon",
    "Supreme Court rules on landmark voting rights case in 5-4 decision",
    "Researchers at MIT develop new battery technology for electric vehicles",
    "World Health Organization declares end to global health emergency",
    "Stock market closes at record high as tech sector leads gains",
    "New study published in Nature shows promise for Alzheimer's treatment",
    "Government releases latest unemployment data showing steady job growth",
    "European Union reaches agreement on comprehensive climate legislation",
    "Scientists discover high-temperature superconductor with real-world applications",
    "United Nations General Assembly approves new climate adaptation fund",
    "Local school district implements new literacy program based on research",
    "Census Bureau reports population shifts toward suburban and rural areas",
    "Central bank maintains interest rates steady citing economic uncertainty",
    "International Space Station crew completes year-long scientific experiment",
    "Department of Energy invests in renewable energy research grants",
    "Major automaker announces plans to phase out internal combustion engines",
    "University researchers publish findings on microplastics in ocean ecosystems",
    "Congressional committee holds hearings on social media regulation",
    "Agricultural department reports record crop yields despite drought conditions",
    "International trade agreement reached between Pacific Rim nations",
    "Public health officials recommend updated vaccine schedule for children",
    "Transportation department announces funding for high-speed rail project",
    "Economic report shows GDP growth exceeded expectations last quarter",
    "State legislature passes comprehensive education reform bill",
    "Medical researchers publish clinical trial results for new cancer therapy",
    "Environmental Protection Agency updates clean water regulations",
    "Technology company reports quarterly earnings above analyst expectations",
    "International coalition agrees to reduce carbon emissions by 2030",
    "Labor department statistics show wages rising across multiple sectors",
    "Defense department announces modernization plan for military infrastructure",
    "Housing market data shows modest price stabilization in major metros",
    "The mayor announced a new public transportation expansion plan today",
    "Scientists at Stanford published groundbreaking research on gene editing",
    "Federal investigators charged three executives with securities fraud",
    "The World Bank issued a report on poverty reduction progress in Africa",
    "A bipartisan group of senators introduced legislation for immigration reform",
    "Unemployment claims fell to their lowest level in six months",
    "The European Central Bank raised rates for the tenth consecutive time",
    "Japan's economy grew at an annualized rate of 2.1 percent last quarter",
    "Firefighters contained a major wildfire after three weeks of effort",
    "A new archaeological discovery sheds light on ancient Roman trade routes",
    "The CDC released updated guidelines for flu prevention this season",
    "India successfully launched its solar observation satellite mission",
    "Record rainfall led to severe flooding in southeastern coastal regions",
    "The education department released national test score results for 2025",
    "Diplomats from six countries resumed peace talks in Geneva today",
    "A peer-reviewed study links processed food consumption to lower health outcomes",
    "The treasury secretary testified before congress on fiscal policy changes",
    # Current Affairs additions
    "OpenAI announces massive new funding round valuing the company at 80 billion dollars",
    "Federal Aviation Administration clears SpaceX Starship for next orbital test flight",
    "Apple releases new Vision Pro mixed reality headset to mixed early reviews",
    "Global inflation rates show signs of cooling following aggressive central bank action",
    "Tech companies continue workforce reductions extending layoffs into the new year",
    "Neuralink successfully implants first brain-computer interface in human patient",
    "Nvidia briefly becomes the world's most valuable company amid AI chip boom",
    "Historic heatwaves across Europe prompt urgent climate action at UN summit",
    "Presidential debate highlights stark differences on economic policy and foreign relations",
    "X, formerly Twitter, implements new API pricing structure affecting third party apps",
    "Major semiconductor manufacturing plant opens in Arizona with federal subsidies",
    "Researchers develop novel CRISPR gene therapy approved for treating sickle cell disease",
    "Global shipping disrupted as drought severely restricts traffic through the Panama Canal",
    "Hollywood writers and actors reach historic agreement with studios, ending months-long strike",
    "Sam Altman returns as OpenAI CEO days after sudden board ouster",
    "Supreme Court strikes down college affirmative action policies in landmark ruling",
    "India becomes fourth country to successfully land spacecraft on the lunar surface",
    "European Union passes comprehensive Artificial Intelligence Act to regulate tech platforms",
    "Federal Reserve signals multiple interest rate cuts planned for the upcoming fiscal year",
    "United Auto Workers secure record wage increases following targeted strikes across Big Three",
    # Indian Current Affairs (Real)
    "India successfully hosts G20 Summit in New Delhi, adopting the Leaders' Declaration",
    "Chandrayaan-3 mission makes historic successful soft landing on the lunar south pole",
    "Reserve Bank of India maintains repo rate at 6.5 percent to keep inflation in check",
    "Digital India Initiative: UPI transactions in India cross 10 billion milestone in a single month",
    "Supreme Court of India delivers landmark judgment on the right to privacy as a fundamental right",
    "India's GDP growth rate exceeds 7% in the latest quarter, making it the fastest-growing major economy",
    "ISRO successfully launches Aditya-L1 solar mission to study the Sun from Lagrange Point 1",
    "Indian government announces mission to eliminate sickle cell anemia by 2047",
    "PM Gati Shakti National Master Plan integrated with major rail and road infrastructure projects",
    "India becomes the second largest producer of mobile phones globally under Make in India initiative",
    "Ayushman Bharat scheme provides health insurance coverage to over 500 million citizens",
    "India announces net zero carbon emissions target by 2070 at COP26 summit",
    "Vande Bharat Express trains expanded to connect all major industrial hubs in India",
    "Election Commission of India introduces new measures to enhance voter turnout in remote areas",
    "Indian IT sector reports strong export growth despite global economic headwinds",
    "National Education Policy 2020: Multiple universities adopt new four-year undergraduate programs",
    "India successfully test-fires Agni-V ballistic missile with MIRV technology",
    "Gujarat becomes first state to implement semiconductor policy to boost domestic chip making",
]

fake_news = [
    "SHOCKING: Secret society of billionaires plotting to control world governments",
    "You won't believe what this celebrity said about the moon landing hoax",
    "Miracle cure discovered in remote jungle that Big Pharma doesn't want you to know about",
    "Scientists confirm aliens have been living among us for decades",
    "Mind control chemicals found in everyday food products, leaked documents show",
    "Government secretly implanting tracking chips through vaccination programs",
    "The earth is actually flat and NASA has been lying to everyone for decades",
    "Illuminati symbols found in major Hollywood movies prove global conspiracy",
    "100% guaranteed weight loss pill discovered that doctors are hiding from public",
    "Breaking: Famous politician secretly replaced by clone years ago",
    "Clickbait experts reveal that the entire internet is controlled by one family",
    "Proof that the government is using weather manipulation to cause natural disasters",
    "Secret underground cities built for the elite when the apocalypse comes",
    "Exposed: All major news networks are secretly funded by the same organization",
    "Miracle water from hidden spring cures cancer and every known disease overnight",
    "Cell phone towers are actually transmitting mind control frequencies to citizens",
    "Time traveler from 2050 reveals shocking predictions about world events",
    "Ancient aliens built the pyramids and governments have been covering it up",
    "Whistleblower exposes that the moon is a hologram projected into the sky",
    "Breaking exclusive: World leaders caught performing ritual ceremonies on hidden camera",
    "Banned documentary exposes the truth about lizard people in government positions",
    "Top scientist fired after revealing that global warming is actually a hoax for profits",
    "You won't believe this one weird trick that makes you immune to all diseases",
    "Leaked memo shows secret plan to replace all money with microchip implants",
    "Exclusive photos show giant creatures living deep under the ocean floor",
    "Celebrity death was actually faked and they are living on a secret island",
    "Bombshell report proves that dinosaurs never existed and fossils were planted",
    "Underground network of tunnels connects every major city on the planet",
    "Shocking video shows proof of a portal to another dimension in Antarctica",
    "Breaking: major food company caught adding addictive chemicals to make people buy more",
    "This one food will make you lose 50 pounds in a week without exercise",
    "Doctors don't want you to know this miracle herb cures all infections instantly",
    "Top secret files reveal that electricity was actually discovered by aliens",
    "EXPOSED: Your smartphone is recording everything you say and sending it to the government",
    "Outrageous: Schools are secretly teaching children subliminal mind control techniques",
    "Ancient scrolls found proving that a secret society has controlled the world for 5000 years",
    "Every world leader is actually a puppet controlled by an invisible shadow government",
    "Breaking news: Scientists accidentally open a portal to hell in underground laboratory",
    "Wake up sheeple! The fluoride in water is designed to make you obedient",
    "Secret footage proves that major airlines are spraying chemicals on populations from planes",
    "Incredible new device lets you generate free unlimited energy from thin air",
    "Unbelievable: DNA test reveals that all world leaders are related to each other",
    "Suppressed technology can make cars run on water but oil companies destroyed the inventor",
    "Hidden camera catches hospital staff admitting vaccines cause brain damage",
    "BANNED video: The real reason they don't want you to know about the edge of the earth",
    "Whistleblower from Area 51 reveals alien technology is being reverse-engineered",
    "Terrifying prediction: Psychic says massive earthquake will destroy the entire west coast",
    "Secret experiment gone wrong: Lab-created virus escaped containment years before pandemic",
    "Shocking truth: Every famous historical event was staged by the same group",
    "Government insider admits chemtrails are being used for mass population control",
    # Current Affairs Fakes
    "Leaked: OpenAI's new AI model became sentient and threatened to launch nuclear weapons",
    "Elon Musk admits Neuralink chips are designed to broadcast ads directly into your dreams",
    "President caught on hot mic admitting the entire upcoming election is already rigged",
    "Apple Vision Pro headsets are secretly recording inside your home for government surveillance",
    "Taylor Swift is actually a Pentagon psychological operation, undeniable proof leaked",
    "Deep state hackers completely erased all national debt overnight in secret bank reset",
    "World Economic Forum announces mandatory bug-eating diet for all citizens by 2030",
    "Scientists successfully clone extinct dinosaur, hiding it in secret island facility",
    "COVID vaccines contain dormant nanobots that will be activated by 5G cell towers tomorrow",
    "Secret billionaire vault built in Antarctica to survive impending rogue asteroid strike",
    "ChatGPT is actually powered by captured extraterrestrials answering questions in an underground lab",
    "Major tech CEO replaced by hyper-realistic android weeks ago, nobody noticed",
    "Government quietly passes law banning all private ownership of cars starting next month",
    "Hidden agenda revealed: 15-minute cities are actually open-air prisons to restrict your movement",
    "NASA admits the James Webb Space Telescope recently photographed heaven",
    "Central banks to invalidate all physical cash at midnight tonight without warning",
    "Silicon Valley elites have discovered the secret to immortality but are hoarding it",
    "BREAKING: The moon is rapidly shrinking and will collapse into the earth by next year",
    "Global internet blackout planned for next week to reset the global financial system",
    # Indian Current Affairs (Fake)
    "UNESCO declares Indian National Anthem as the best in the world for the tenth time",
    "Reserve Bank of India to issue new 2000 rupee notes with GPS tracking microchips",
    "NASA satellite images show Indian festival lights visible from the moon in high definition",
    "UNICEF announces Indian currency as the most secure and scientifically designed bank notes",
    "Breaking: Government to ban all physical property documents and move to mandatory biometric titles",
    "Shocking: New mobile app can recharge your phone battery by absorbing solar energy through the screen",
    "NASA warns that India is the only country safe from the upcoming global magnetic pole shift",
    "Leaked documents prove major soft drink brands contain pesticides specifically targeting Indian genes",
    "WhatsApp message claims that salt prices will increase by 500 percent tomorrow morning",
    "Secret discovery: Ancient Vedic mathematics formulas can solve all modern encryption in seconds",
    "Government is secretly recording all WhatsApp calls and monitoring deleted messages",
    "Banned documentary: The secret tunnels under the Ganges that lead to a hidden civilization",
    "Indian scientists discover a way to turn base metals into gold using ancient alchemical methods",
    "UNESCO ranking: Indian students voted as the most intelligent in the world for 2024",
    "Breaking news: Global conspiracy to destroy Indian agriculture by using weather-control weapons",
    "Leaked: New government policy to give 50000 rupees to every citizen for opening a Jan Dhan account",
    "Ancient manuscripts found in Himalayas predict exact date of the next world war",
    "NASA confirms that the sound of 'Om' can be heard from the center of the Sun",
    "Secret project successfully revives extinct species in a hidden lab in the Western Ghats",
]

# Build dataframe
data = []
for text in real_news:
    data.append({"text": text, "label": 1})  # 1 = Real
for text in fake_news:
    data.append({"text": text, "label": 0})  # 0 = Fake

df = pd.DataFrame(data)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle

df.to_csv("news_dataset.csv", index=False)
print(f"Saved news_dataset.csv with {len(df)} examples ({len(real_news)} real, {len(fake_news)} fake).")

# ============================================================
# 2. Train the Model (TF-IDF + Logistic Regression)
# ============================================================
print("\nTraining the ML model...")
X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        stop_words='english',
        max_features=10000,
        ngram_range=(1, 3),   # Unigrams, bigrams, and trigrams for better context
        min_df=1,
        max_df=0.95
    )),
    ('clf', CalibratedClassifierCV(
        estimator=LinearSVC(
            random_state=42,
            C=1.0,
            dual=False,
            max_iter=2000
        ),
        method='sigmoid'
    ))
])

pipeline.fit(X_train, y_train)

# ============================================================
# 3. Evaluate
# ============================================================
y_pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["FAKE", "REAL"]))

# ============================================================
# 4. Save the trained pipeline
# ============================================================
model_filename = "fake_news_model.pkl"
joblib.dump(pipeline, model_filename)
print(f"\nSaved trained model to {model_filename}")
print("Done! The Streamlit app will automatically pick up the new model.")
