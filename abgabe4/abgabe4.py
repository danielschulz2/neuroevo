# Neuroevo Abgabe 4 von:
# Daniel Schulz 10051391
# Zana Abe 10051375

from mnist import *
from tqdm import tqdm
import numpy as np
import copy


# Aufgabe 1
check_and_download_mnist_files()

x_train = load_mnist_images(TRAIN_IMAGES_PATH)  # trainingsbilder
y_train_raw = load_mnist_labels(TRAIN_LABELS_PATH)  # labels (0-9)

x_test = load_mnist_images(TEST_IMAGES_PATH)
y_test_raw = load_mnist_labels(TEST_LABELS_PATH)

# Labels, die Ziffern sind, werden durch ihre One-Hot-Representation ersetzt
y_train = np.eye(10)[y_train_raw]
y_test = np.eye(10)[y_test_raw]

print(f"Trainingsdaten: {x_train.shape}, Labels: {y_train.shape}")
print(f"Testdaten: {x_test.shape}, Labels: {y_test.shape}")


# Aufgabe 2
def relu(x):
    return np.maximum(0, x)


def softmax(x):
    # axis = 1 sorgt dafür, dass der größte Wert im Batch gesucht wird
    # (für den Trick auf dem Aufgabenblatt)
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / np.sum(e_x, axis=1, keepdims=True)


# Aufgabe 3 (bias für Aufgabe 7 bereits mit drin)
def init_params(input_size=784, hidden_size=100, output_size=10):
    params = {
        # Weights-Matrizen werden zufällig initialisiert.
        # Die Multiplikation mit 0.01 dient dazu, dass die Werte
        # nicht zu groß werden. W1 verbindet die 784 Eingänge mit 100
        # Neuronen, während W2 die 100 Neuronen mit den 10 Ausgängen verbindet.
        # Die Bias-Vektoren werden mit 0 initialisiert.
        "W1": np.random.randn(input_size, hidden_size) * 0.01,
        "b1": np.zeros((1, hidden_size)),
        "W2": np.random.randn(hidden_size, output_size) * 0.01,
        "b2": np.zeros((1, output_size))
    }
    return params


params = init_params()


def forward_pass(X, params):
    # Hidden Layer: z1 = X*W1 + b1
    z1 = np.dot(X, params["W1"]) + params["b1"]
    a1 = relu(z1)

    # Output Layer: z2 = a1*W2 + b2
    z2 = np.dot(a1, params["W2"]) + params["b2"]
    a2 = softmax(z2)

    cache = {"X": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2}
    return a2, cache


# Test-Batch erstellen
batch_X = x_train[:32]
predictions, cache = forward_pass(batch_X, params)

print(f"Input Shape: {batch_X.shape}")   # Sollte (32, 784) sein
print(f"Output Shape: {predictions.shape}")  # Sollte (32, 10) sein


# Aufgabe 4

def cross_entropy_loss(y_true, y_pred):
    # Ich addiere ein winziges Epsilon, um log(0) zu vermeiden
    epsilon = 1e-10
    y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
    # Ich normalisiere hier nochmal basierend auf der Batch-Größe
    n_samples = y_true.shape[0]
    loss = -np.sum(y_true * np.log(y_pred)) / n_samples
    return loss


def loss_derivative(y_true, y_pred):
    epsilon = 1e-10
    y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
    return - (y_true / y_pred)


def relu_derivative(z):
    return np.where(z > 0, 1, 0)


def output_layer_gradient(y_true, y_pred):
    return y_pred - y_true


# Aufgabe 5
def backward_pass(params, cache, y_true, learning_rate=0.1):
    # Ich hole die gespeicherten Zwischenwerte aus dem Forward Pass
    X = cache["X"]
    a1 = cache["a1"]
    a2 = cache["a2"]
    z1 = cache["z1"]
    n_samples = X.shape[0]

    # Output Layer
    dz2 = output_layer_gradient(y_true, a2)  # Ableitung des loss
    # Berechnung der Auswirkung der Gewichte und des Bias auf den loss
    dW2 = np.dot(a1.T, dz2) / n_samples
    db2 = np.sum(dz2, axis=0, keepdims=True) / n_samples

    # Fehler vom Output Layer wird zum Hidden Layer propagiert
    da1 = np.dot(dz2, params["W2"].T)
    dz1 = da1 * relu_derivative(z1)
    dW1 = np.dot(X.T, dz1) / n_samples
    db1 = np.sum(dz1, axis=0, keepdims=True) / n_samples

    # Updates
    params["W1"] -= learning_rate * dW1
    params["b1"] -= learning_rate * db1
    params["W2"] -= learning_rate * dW2
    params["b2"] -= learning_rate * db2

    return params


# Aufgabe 6

# Vorhersage-Indizes werden mit den echten Label-Indizes verglichen.
# Die 10 Wahrscheinlichkeiten für jedes Bild, die aus der Softmax-Funktion
# kommen, werden mit argmax auf den höchsten Wert reduziert.
# Der Ausgabewert berechnet den Anteil der korrekten Treffer. Ein Wert von
# 100 bedeutet, dass jedes Bild im Batch richtig erkannt wurde.
def get_accuracy(y_true, y_pred):
    predictions = np.argmax(y_pred, axis=1)
    labels = np.argmax(y_true, axis=1)
    return np.mean(predictions == labels) * 100


def train(X_train, y_train, X_test, y_test, params, epochs=5, batch_size=25, lr=0.1):
    n_samples = X_train.shape[0]

    for epoch in range(epochs):
        # Daten für die Epoche mischen
        permutation = np.random.permutation(n_samples)
        X_shuffled = X_train[permutation]
        y_shuffled = y_train[permutation]

        # Mini-Batch Training
        pbar = tqdm(range(0, n_samples, batch_size), desc=f"Epoche {epoch + 1}/{epochs}")
        for i in pbar:
            X_batch = X_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size]

            y_pred, cache = forward_pass(X_batch, params)
            loss = cross_entropy_loss(y_batch, y_pred)
            params = backward_pass(params, cache, y_batch, lr)

            # Progress Bar aktualisieren
            if i % 100 == 0:
                acc = get_accuracy(y_batch, y_pred)
                pbar.set_postfix({"loss": f"{loss:.4f}", "acc": f"{acc:.1f}%"})

        # Test-Set Evaluation nach jeder Epoche
        test_pred, _ = forward_pass(X_test, params)
        test_acc = get_accuracy(y_test, test_pred)
        print(f"Ende Epoche {epoch + 1}. Test Accuracy: {test_acc:.1f}%.")

    return params


'''
# Training starten
trained_params = train(x_train, y_train, x_test, y_test, params)

# Ein Beispielbild aus dem Testset wählen
index = 67
test_image = x_test[index:index + 1]
true_label = y_test[index]

# Vorhersage mit trainierten Parametern machen
prediction_probs, _ = forward_pass(test_image, trained_params)
predicted_label_index = np.argmax(prediction_probs)

print(f"Das Modell sagt: {predicted_label_index}")
plot_mnist_example(x_test[index], true_label)
'''







'''
Ab hier fängt Abgabe 4 an, alles hier drüber habe ich aus Abgabe 3 kopiert.
'''


# Aufgabe 1

def mutate(params, mutation_rate=0.1, mutation_strength=0.02):
    # Mutiert die Gewichte und Biases durch Hinzufügen von Gaussian Noise.
    # Erstellt eine Kopie, um die Eltern-Parameter nicht direkt zu überschreiben.
    mutated_params = {}

    for key, matrix in params.items():
        # Maske erstellen (Welche Gewichte sollen mutieren)
        mutation_mask = np.random.rand(*matrix.shape) < mutation_rate

        # Gaussian noise
        noise = np.random.randn(*matrix.shape) * mutation_strength

        # Nur dort Noise addieren, wo die Maske True ist
        mutated_params[key] = np.where(mutation_mask, matrix + noise, matrix)

    return mutated_params


'''
Überlegungen zu Crossover: 
Wir haben bereits in einer vorherigen Abgabe
mit Uniform Crossover gearbeitet, wir könnten uns also überlegen, es hier
genau so zu probieren. In dem Fall würde jedes Gewicht eine fifty-fifty Chance
haben, von Elternteil A oder B vererbt zu werden.
Im Fall eines neuronalen Netzes macht das aber wenig Sinn. An einem Beispiel kann
man das gut erklären: Angenommen, wir haben ein Modell, das Neuron 10 benutzt, um
den oberen Bogen einer "3" zu erkennen, und Neuron 11 benutzt, um den unteren Bogen
zu erkennen. Nun benutzt Modell B die Neuronen 10 und 11 genau andersrum für die
beiden Bögen. Wenn wir nun ein Crossover durchführen und durch Zufall das Kind
Neuron 10 von A erbt und Neuron 11 von B, dann hat es zwei Neuronen, die den oberen
Bogen erkennen, aber keine, die den unteren Bogen erkennen. So haben wir aus zwei
fitten Eltern ein unfittes Kind bekommen.

Des Weiteren macht es keinen Sinn, weil die Gewichte in einem neuronalen Netz
nicht isoliert von einander arbeiten. In meiner Architektur macht ein
spezifisches Gewicht in W2 nur Sinn, weil die Gewichte in W1 genau die richtigen
Features für dieses Neuron liefern. Crossover würde dieses aneinander angepasste
Verhalten zerstören.
'''


# Aufgabe 2

# Fitnessfunktion, evaluiert die gesamte Population auf einem Daten-Batch
def evaluate_population(population, X_batch, y_batch):
    # Liste für alle Fitnesses unserer Population
    fitnesses = []
    for individual in population:
        # Forward Pass für das Individuum. Cache kann ignoriert werden,
        # weil wir ja kein Backward Pass machen
        y_pred, _ = forward_pass(X_batch, individual)
        # Fitness = Accuracy auf dem aktuellen Batch
        fit = get_accuracy(y_batch, y_pred)
        fitnesses.append(fit)
    return np.array(fitnesses)


# Elitist Selection, wählt strikt die besten Individuen aus
def elitist_selection(population, fitnesses, num_elites):
    # Sortiert Indizes nach Fitness absteigend
    sorted_indices = np.argsort(fitnesses)[::-1]
    # Die besten unverändert übernehmen
    elites = [copy.deepcopy(population[i]) for i in sorted_indices[:num_elites]]
    return elites


# Fitness Proportional Selection, wählt Individuen zufällig, aber proportional zu ihrer Fitness aus
def proportional_selection(population, fitnesses, num_to_select):
    total_fitness = np.sum(fitnesses)

    # falls am Anfang alle eine Fitness von 0 haben
    if total_fitness == 0:
        probs = np.ones(len(fitnesses)) / len(fitnesses)
    else:
        probs = fitnesses / total_fitness

    # Indizes basierend auf den Wahrscheinlichkeiten ziehen
    selected_indices = np.random.choice(len(population), size=num_to_select, p=probs)
    selected_individuals = [copy.deepcopy(population[i]) for i in selected_indices]
    return selected_individuals


def train_evolutionary(X_train, y_train, X_test, y_test, pop_size=30, generations=50,
                       batch_size=500, strategy="elitist", mutation_rate=0.1, mutation_strength=0.02):
    # Population initialisieren
    population = [init_params() for _ in range(pop_size)]

    print(f"Evolutionäre Strategie: {strategy}")

    for gen in range(generations):
        # Zufälligen Batch für diese Generation ziehen
        idx = np.random.choice(X_train.shape[0], batch_size, replace=False)
        X_batch, y_batch = X_train[idx], y_train[idx]

        # Fitness berechnen
        fitnesses = evaluate_population(population, X_batch, y_batch)

        best_idx = np.argmax(fitnesses)
        best_fitness = fitnesses[best_idx]
        mean_fitness = np.mean(fitnesses)

        if (gen + 1) % 10 == 0 or gen == 0:
            print(f"Gen {gen + 1}/{generations} | Best Fit (Batch): {best_fitness:.1f}% | Mean Fit: {mean_fitness:.1f}%")

        # Selektion & Fortpflanzung
        next_generation = []

        if strategy == "elitist":
            '''
            ich habe hier experimentiert mit verschiedenen Werten, um die Größe
            von num_elites zu bestimmen, bspw. sorgt die 20 dafür, dass nur 1/20,
            also 5 Prozent der Population zur Elite gehören.
            '''
            num_elites = max(2, pop_size // 20)
            elites = elitist_selection(population, fitnesses, num_elites)
            next_generation.extend(elites)  # Eliten kommen unmutiert weiter

            # Rest der Population durch mutierte Eliten auffüllen
            while len(next_generation) < pop_size:
                parent = np.random.choice(elites)
                child = mutate(parent, mutation_rate, mutation_strength)
                next_generation.append(child)

        elif strategy == "proportional":
            '''
            Hier kann man analog zu oben bestimmen, wie viel Prozent der Population
            in den Pool der Fitten kommen, aus denen ausgewählt wird,
            in diesem Fall habe ich 10% drin. Kleiner Spoiler
            hier für die Diskussion unten: der ausgewählte Wert hier ist nicht so wichtig
            wie oben, ob jetzt hier eine 10 oder 5 oder 2 steht hat nach meinen Tests
            keinen großen Unterschied gemacht.
            '''
            num_parents = pop_size // 10
            parents = proportional_selection(population, fitnesses, num_parents)
            next_generation.extend(parents)

            # Kinder sind mutierte Kopien der Eltern
            while len(next_generation) < pop_size:
                parent = np.random.choice(parents)
                child = mutate(parent, mutation_rate, mutation_strength)
                next_generation.append(child)

        population = next_generation

    # Am Ende das beste Individuum auf dem gesamten Testset evaluieren
    final_fitnesses = evaluate_population(population, X_test, y_test)
    best_final_model = population[np.argmax(final_fitnesses)]
    final_test_acc = np.max(final_fitnesses)

    print("Training Beendet")
    print(f"Finale Test-Accuracy des besten Modells: {final_test_acc:.2f}%")

    return best_final_model


'''
Ich komme mit diesen Einstellungen auf eine Laufzeit von circa einer Minute
und consistently auf über 50% Accuracy. Dadurch, dass mein Laptop eine
ziemliche Tomate ist, sollte das mit Gewissheit im Rahmen der Erwartungen
der Aufgabe sein.
'''
# Zwischen "elitist" und "proportional" switchen
best_model = train_evolutionary(x_train, y_train, x_test, y_test,
                                pop_size=20, generations=300,
                                batch_size=1000, strategy="elitist")


'''
Nach ein bisschen rumexperimentieren bin ich zu folgenden Ergebnissen gekommen:

"Elitist" schneidet mehr oder weniger immer besser ab als "proportional".

Mehr Generationen erlauben offensichtlich mehr Zeit, weshalb größere Werte hier helfen.
Ich finde generations=300 einen guten Wert, da das Training dann immer noch recht kurz
ist, man aber normalerweise immer den Trand erkennen kann.

Die Größe der Population hat auch einen recht offensichtlichen Effekt aufs Training,
je mehr Individuen, desto mehr Auswahl hat die Evolution. Jedoch hat das zumindest
während meiner Tests keinen all zu großen Unterschied gemacht. Wenn ich die pop_size
von 20 auf 40 verdoppelt habe, hat das Training deutlich länger gedauert, das beste Model
war jedoch nur ein paar Prozent besser als davor.

Die Größe des Batches hatte insgesamt auch einen vernachlässigbaren Effekt auf die Resultate.
Bei meinen Tests hat sich die Accuracy bei größeren Batches kaum verbessert, der Algorithmus
hat nur deutlich länger gebraucht. Insgesamt fand ich batch_size=1000 sehr angemessen, da
der Algorithmus bei dem Wert noch recht schnell ist und größere Werte keine nennenswerten
Verbesserung bei der Accuracy ergaben.

Sehr interessant war die Wahl der Größe der Eliten für die proportionale bzw. elitäre
Selektion. Bei "elitist" konnte ich eine klare Tendenz erkennen: Bei der Accuracy des besten
Models hat eine "elitärere" Elite (bspw. 5 Prozent) bessere Ergebnisse, jedoch ist die
Verbesserung nicht sensationell sondern beläuft sich auf nur circa 5-10%. Dafür werden die
Modelle am Anfang deutlich schneller besser bzw. konvergieren schneller, wenn man eine kleinere
Elite hat. Bei "proportional" konnte ich jedoch (wie bereits oben im Code angemerkt) keinen
signifikanten Unterschied erkennen, wenn man die größe der fitten Gruppe verändert. Der einzige
bemerkbare Unterschied war die Variabilität beim Training. Wenn ich kleinere Gruppen eingestellt
habe, war die durchschnittliche Fitness und die beste Fitness deutlich mehr am Schwanken. Es kam
auch häufiger vor, dass die Accuracy am steigen war, nur damit sie durch Zufall einbricht und
signifikant schlechter wird. Dies wird eine Folge der diskutierten Punkte aus Aufgabe 1 sein.
'''


# Aufgabe 3

# Ich lasse hier nochmal das Training mit Backpropagation als Vergleich laufen
trained_params = train(x_train, y_train, x_test, y_test, params)

'''
Wie wir sehen ist das Training mit Backpropagation deutlich besser als mit Neuroevolution.
Ich komme bei Backpropagation nach nur wenigen Sekunden Training auf über 95%, während der
evolutionäre Algorithmus mit großer Mühe auf 50-60% kommt (ich musste schon etwas länger
mit den Hyperparametern spielen, um auf diesen Wert zu kommen). Dies ist gewissermaßen eine
offensichtliche Folge des Punktes, der bereits in Aufgabe 1 diskutiert wurde: Während der
Algorithmus bei der Backpropagation mit Gradient Descent gezielt in Richtung Verbesserung
geht, hofft der evolutionäre Algorithmus, dass der Zufall ihn in die richtige Richtung lenkt.

Deshalb ist auch ein Vergleich der Trainingszeiten unfair. Ich kann den Backpropagation-Algorithmus
nach wenigen Epochen und nach wenigen Sekunden abbrechen, weil eine so hohe Accuracy erreicht wurde,
aber der evolutionäre Algorithmus kann gut mal mehr als eine Minute und hunderte Generationen
laufen und erreicht nicht ansatzweise die Accuracy des Backprop-Algorithmus.

Um beide Algorithmen besser vergleichen zu können bzgl. der Trainingszeit, kann man die totale
Anzahl an "Forward-Pass-Äquivalenten" (FPA) zählen, die man beim Training benötigt. Da der evolutionäre Algorithmus immer
nur durch den Batch durchgeht, ist die Menge an FPA dadurch beschränkt, während der
Backprop-Algorithmus durch alle 60000 Trainings-Cases durchgeht.

Insgesamt kommt man auf folgende Formeln: Der Aufwand in FPA für den Backprop-Algo lässt sich
durch die Formel "3 * Anzahl Epochen * Anzahl Trainingsdaten" beschreiben. Pro Epoche geht der
Algorithmus alle 60000 Trainingsdaten durch und macht einen Forward-Pass und einen
Backward-Pass. Es scheint eine bekannte Schätzung zu sein, dass ein Backward-Pass ungefähr
doppelt so aufwändig ist wie ein Forward-Pass, weswegen wir auf die 3 kommen. Ich habe unten
Referenzen verlinkt, die dies behaupten.

Beim evolutionären Algorithmus kommen wir auf die Formel "Anzahl Generationen * Populationsgröße *
Batch-Größe".

Für unsere Beispiele ergeben sich folgende Aufwands-Werte:
Backprop-Algo: 3 * 5 * 60 000 = 900 000
Evo Algo: 20 * 300 * 1000 = 6 000 000

Wie wir sehen ist in dieser Rechnung der evolutionäre Algorithmus zwar aufwändiger, 
trotzdem ist das Ergebnis schlechter.
'''


'''
http://www.cs.toronto.edu/~rgrosse/courses/csc321_2017/slides/lec6.pdf
https://ai.stackexchange.com/questions/38085/why-should-one-expect-the-backward-pass-to-take-twice-as-long-as-the-forward-pas
https://medium.com/@marvelous_catawba_otter_200/a-brief-discussion-the-computational-cost-of-backward-propagation-is-approximately-twice-that-of-5dd0eac9b389
'''