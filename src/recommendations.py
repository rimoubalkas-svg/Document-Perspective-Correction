def advice(values, uncertain=False):
    messages = []
    if values["sharpness"] < 80:
        messages.append("Flou possible. Stabilisez la caméra et refaites la mise au point.")
    if values["brightness"] < 75 or values["dark"] > .4:
        messages.append("Photo sombre. Améliorez l’éclairage.")
    if values["brightness"] > 230 or values["bright"] > .8:
        messages.append("Surexposition possible. Évitez la lumière directe.")
    if values["contrast"] < 28:
        messages.append("Faible contraste. Essayez un éclairage plus uniforme.")
    if uncertain:
        messages.append("Bords incertains. Cadrez les quatre coins sur un fond contrasté.")
    return messages
