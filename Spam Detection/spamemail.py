from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = ["Win money now","Limited offer","Hello friend","Let's meet","Claim prize","Dinner tonight"]
labels = [1,1,0,0,1,0]

cv = CountVectorizer()
X = cv.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

test = ["Win free money"]
test_vec = cv.transform(test)

result = model.predict(test_vec)
print(result[0])