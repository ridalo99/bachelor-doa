# Schallortung mit vier Mikrofonen

Quellcode und Auswertungsartefakte zu meiner Informatik-Bachelorarbeit an der TU Dortmund. Thema der Arbeit war die Entwicklung eines Schallsignalortungssystems für autonome Schiffe auf Basis von ROS 2. Der Prototyp schätzt aus gespeicherten Mehrkanalaufnahmen den Einfallswinkel einer Schallquelle.

## Ansatz

- **GCC-PHAT** schätzt Zeitunterschiede zwischen Mikrofonpaaren.
- **SRP-PHAT** und **MUSIC** wurden anhand eigener Innen- und Außenmessungen verglichen.
- Die **ROS-2-Anbindung** stellt die dateibasierte Auswertung als Knoten bereit.

## Dateien

| Pfad | Inhalt |
| --- | --- |
| [src/doa](src/doa) | Signalverarbeitung, Mikrofongeometrie und Schätzverfahren |
| [src/scripts/05_estimate_doa.py](src/scripts/05_estimate_doa.py) | Auswertung einer Mehrkanalaufnahme |
| [src/doa_ros2/doa_node.py](src/doa_ros2/doa_node.py) | ROS-2-Anbindung |
| [configs](configs) | Mikrofon- und Kalibrierkonfigurationen |
| [results](results) | Gespeicherte Auswertungen |

## Lokal einsteigen

Mit Python 3.10 oder neuer im Repository-Ordner:

```bash
python3 -m venv .venv-local
source .venv-local/bin/activate
python -m pip install -e .
PYTHONPATH=src python src/scripts/05_estimate_doa.py --help
```

Der letzte Befehl zeigt die Parameter für die Auswertung einer passenden Mehrkanal-WAV-Datei. Der ROS-2-Knoten braucht zusätzlich eine eigene ROS-2-Umgebung.

## Beispielauswertung

![Vergleich zwischen Referenzwinkeln und geschätzten Winkeln](plot_ground_truth_vs_estimate.png)
