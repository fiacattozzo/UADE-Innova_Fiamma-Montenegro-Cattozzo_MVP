import pyttsx3

e = pyttsx3.init('sapi5')
for v in e.getProperty("voices"):
    print(v.id, "|", v.name)

