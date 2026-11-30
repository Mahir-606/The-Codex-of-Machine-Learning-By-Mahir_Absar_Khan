# ---- Step 1 — Tools ----
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix

# ---- Step 2 — A small collection of real-looking text messages ----
spam = [
 "WIN a FREE prize now, click the link", "Congratulations you won cash, claim now",
 "URGENT your account is locked, verify now", "Free entry to win a holiday, text WIN",
 "You have been selected for a cash reward", "Claim your free gift card today only",
 "Lowest price loans, apply now, no checks", "Hot singles near you, click now",
 "Winner! Reply YES to claim your prize", "Get rich quick, limited offer, act now",
 "Free ringtones, text STOP to cancel", "Your prize is waiting, call this number",
 "Cheap meds online, order now", "Exclusive deal just for you, buy now",
 "You won a free phone, click to claim", "Cash bonus credited, verify your details"]
ham = [
 "Are we still meeting for lunch today?", "Can you send me the notes from class",
 "Happy birthday! Have a great day", "I will be home late, start dinner",
 "Did you finish the maths homework?", "Let's watch the match tonight",
 "Mum says call her when you can", "The meeting moved to 3 pm",
 "Thanks for the help yesterday", "Running 10 minutes late, sorry",
 "What time does the film start?", "Bring your football boots tomorrow",
 "See you at the library after school", "Great job on the presentation",
 "Can you pick up milk on the way", "Good night, talk tomorrow"]
texts = spam + ham
labels = np.array([1]*len(spam) + [0]*len(ham))

# ---- Step 3 — Turn words into numbers ----
vec = CountVectorizer(lowercase=True)
X = vec.fit_transform(texts)
print("Messages x vocabulary:", X.shape)

# ---- Step 4 — Train Naive Bayes ----
nb = MultinomialNB(alpha=1.0)
nb.fit(X, labels)
print("Prior P(spam) =", np.exp(nb.class_log_prior_[1]).round(2))

# ---- Step 5 — Test on messages the model has never seen ----
test = ["Claim your free cash prize now",
        "Are you coming to football practice?",
        "URGENT click to verify your account",
        "Thanks, see you at lunch",
        "Win a free holiday, reply now",
        "Can you help me with homework tonight"]
truth = [1, 0, 1, 0, 1, 0]
Xt = vec.transform(test)
pred = nb.predict(Xt)
prob = nb.predict_proba(Xt)[:, 1]
for t, p, pr in zip(test, pred, prob):
    print(f"{'SPAM' if p else 'ham '}  P(spam)={pr:.3f}  {t}")
print("Accuracy:", accuracy_score(truth, pred))

# ---- Step 6 — Do it by hand for one message (with logs) ----
msg = vec.transform(["free cash now"]).toarray()[0]
log_spam = nb.class_log_prior_[1] + msg @ nb.feature_log_prob_[1]
log_ham = nb.class_log_prior_[0] + msg @ nb.feature_log_prob_[0]
p_spam = 1 / (1 + np.exp(log_ham - log_spam))
print(f"By hand: P(spam | 'free cash now') = {p_spam:.4f}")
print(f"sklearn: {nb.predict_proba(vec.transform(['free cash now']))[0,1]:.4f}")

# ---- Step 7 — Which words scream "spam"? ----
words = vec.get_feature_names_out()
ratio = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
top = np.argsort(ratio)[::-1][:10]
print("Spammiest words:", list(words[top[:8]]))
plt.barh(words[top][::-1], ratio[top][::-1])
plt.xlabel("log P(word|spam) - log P(word|ham)")
plt.title("Words that give spam away")
plt.show()

# ---- Step 8 — Bonus: Gaussian NB for measurements ----
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
Xw, yw = load_wine(return_X_y=True)
print("GaussianNB wine accuracy:", cross_val_score(GaussianNB(), Xw, yw, cv=5).mean().round(3))
