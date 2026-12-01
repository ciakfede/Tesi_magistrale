"""       PRE-PROCESSING E ANALISI DATI
              FEDERICO CECCHINI
            ANNO ACCADEMICO 2025/26             """

''' Il pre-processing produce delle liste di liste di DataFrame (una lista contenente più dataframe, per ogni missione e per ogni blocco di sensori) --> fatto su più 
    griglie di riferimento con passo uniforme (0.100s per DVL, 0.200s per IMU e 1s per GPS) --> misurazioni asincrone spostate al decimo di secondo più vicino all'istante 
    reale --> inizio e fine del dataframe per ogni sensore (su singola missione) sono coincidenti per evitare sfasamenti nella valutazione della rete --> i dataframe
    sono poi convertiti in tensori pytorch secondo la medesima struttura di divisioni dei DataFrame

    La classe Post-Processing presenta varie funzioni utili all'analisi dei risultati dell'esecuzione della rete neurale, come la rappresentazione dei grafici e il calcolo 
    dell'errore medio (RMSE) --> è, inoltre, presente una funzione opzionale che permette di separare automaticamente le singole ripetizioni di traiettoria all'interno di 
    una missione (con criterio )
    '''

import numpy as np                              # Libreria per i calcoli matematici
import torch                                    # Libreria per i calcoli matematici
import pandas as pd                             # Libreria per la gestione dei dataframe
import warnings                                 # Libreria per la gestione dei warnings come exception
from pandas.errors import DtypeWarning          # Libreria per la gestione dei warnings di tipo misto nella lettura di un dataframe pandas
import pickle                                   # Libreria per la gestione del formato di salvataggio pickle
import os                                       # Libreria per la gestione dell'interfaccia tra sistema operativo e script
from sklearn.metrics import mean_squared_error  # Libreria per l'utilizzo della funzione per il calcolo dell'errore quadratico medio
import matplotlib.pyplot as plt                 # Libreria per la gestione dell'ambiente grafico
import utm                                      # Libreria per la gestione della conversione di coordinate espresse in gradi (WGS84)
import sys                                      # Libreria che permette di interagire con il Runtime di Python
import re
import seaborn as sns                           # Libreria per la gestione dei box plot e dei violin plot più curati
from matplotlib.lines import Line2D

from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path

# Freccia a ">" (due tratti aperti): punta verso l'alto nel sistema del marker, poi viene ruotata lungo la tangente
CHEVRON = Path([(-0.75, -0.6), (0.0, 0.6), (0.75, -0.6)], [Path.MOVETO, Path.LINETO, Path.LINETO])

pd.set_option('display.max_columns', None)              # Visualizza tutte le colonne (nessun limite al numero)
pd.set_option('display.max_colwidth', None)             # Visualizza tutto il contenuto della cella (evita di troncare stringhe lunghe)
pd.set_option('display.expand_frame_repr', False)       # Evita che le colonne vadano a capo su più righe nel terminale
pd.options.display.max_rows = 100                             # Imposta il numero massimo di righe visualizzabili a schermo

warnings.filterwarnings('error', category=pd.errors.DtypeWarning)           # Forza i DtypeWarning a comportarsi come eccezioni


class PreProcessing:

    # Si inizializza la struttura comune degli elementi appartenenti alla classe
    def __init__(self, reference_frequency='100ms'):

        self.freq = reference_frequency                 # Si assegna alla variabile interna la frequenza base della griglia

        self.config_matrix = {}                         # Si inizializza un dizionario che conterrà, per ogni traiettoria, una lista di stringhe che individuano la combinazione scenario ambientale/scenario operativo associata a ogni missione --> avrà forma {'traiettoria0': ['comb0', 'comb1', ...], 'traiettoria1': [], ...}

        self.raw_dataset = {}                           # Si inizializza un dizionario che una volta riempito avrà forma {'traiettoria0': {'missione1': dataframe, 'missione2': dataframe...}, 'traiettoria1'; {}, ...}

        self.sensors_divided_dataset = {}               # Si inizializza un dizionario che conterrà per ogni missione i dataframe dei singoli sensori su griglia temporale comune --> ha forma {'traiettoria0': {'missione1': {'IMU'; dataframe, 'DVL':dataframe...} , 'missione2': {'IMU'; dataframe, 'DVL':dataframe...}, ...}, 'traiettoria1': {}, ...}

        self.resampled_dataset = {}                     # Si inizializza un dizionario che conterrà per ogni missione il dataframe globale trattato con resampling --> ha forma {'traiettoria0': {'missione1': dataframe, 'missione2': dataframe, ...}, 'traiettoria1': {}, ...}

        self.interpolated_dataset = {}                  # Si inizializza un dizionario che conterrà per ogni missione il dataframe globale trattato con interpolazione --> ha forma {'traiettoria0': {'missione1': dataframe, 'missione2': dataframe, ...}, 'traiettoria1': {}, ...}

        self.pytorch_tensor_dict = {}                   # Si inizializza un dizionario che conterrà per ogni missione i tensori di ogni blocco sensori --> ha forma {'traiettoria0': {'missione1': {'IMU'; tensore, 'DVL':tensore...}, 'missione2': {'IMU'; tensore, 'DVL':tensore...}, ...}, 'traiettoria1': {}, ...}

        self.normalization_parameters_dict = {}         # Dizionario per salvare medie e deviazioni standard --> nella forma {'IMU': {'mean':valore, 'std':valore}, 'DVL': {}...}

        self.warn_count = 0                             # Contatore warning --> da riinizializzare a 0 quando si cambia traiettoria o blocco di sensori

        self.empty_missions_list = []                   # Lista di tuple (traiettoria, combinazione) per cui si sono verificati errori nella fase di pre-processing --> dal momento dell'errore i DataFrame associati nel dizionario sono vuoti

        # Dizionario con i nomi dei sensori e i singoli valori misurati da ognuno --> necessario in csv_analysis
        self.data_labels = {'DVL': ['DVL_Lock', 'DVL_Vx [m/s]', 'DVL_Vy [m/s]', 'DVL_Vz [m/s]', 'DVL_Altitude [m]'],
                            'Attitude': ['Roll [deg]', 'Pitch [deg]', 'Yaw [deg]'],
                            'Depth': ['Depth [m]'],
                            'DepthVel': ['Depth_Rate [m/s]'],
                            'MotorRef': ['Mot_FV [%]', 'Mot_FL [%]', 'Mot_RV [%]', 'Mot_RL [%]', 'Mot_FW1 [%]', 'Mot_FW2 [%]', 'Mot_FW3 [%]', 'Mot_FW4 [%]'],
                            'AxisRef': ['Ref_Vx [%]', 'Ref_Vy [%]', 'Ref_Vz [%]', 'Ref_ωx [%]', 'Ref_ωy [%]', 'Ref_ωz [%]'],
                            'UTMPos': ['UTM_North [m]', 'UTM_East [m]', 'Zone', 'Quality']}

        # Si definiscono i blocchi di sensori con frequenze differenti --> tuple che contengono sia le colonne che la frequenza associata oltre che la lista di destinazione associata all'attributo self --> sono quelli usati per il processing
        self.sensors_labels_dict = {'DVL': ['timestamp', 'DVL_Vx [m/s]', 'DVL_Vy [m/s]', 'DVL_Vz [m/s]', 'DVL_Altitude [m]'],
                                    'IMU': ['timestamp', 'Roll [deg]', 'Pitch [deg]', 'Yaw [deg]'],
                                    'Depth': ['timestamp', 'Depth [m]'],
                                    'DepthVel': ['timestamp', 'Depth_Rate [m/s]'],
                                    'MOT': ['timestamp', 'Mot_FV [%]', 'Mot_FL [%]', 'Mot_RV [%]', 'Mot_RL [%]', 'Mot_FW1 [%]', 'Mot_FW2 [%]'],
                                    'V_ref': ['timestamp', 'Ref_Vx [%]', 'Ref_Vy [%]', 'Ref_Vz [%]', 'Ref_ωx [%]', 'Ref_ωy [%]', 'Ref_ωz [%]'],
                                    'GPS': ['timestamp', 'UTM_North [m]', 'UTM_East [m]']}

        self.min_std = 0.01                         # Soglia minima di deviazione standard per i vari parametri

        self.yaw_dict = {}                          # Si inizializza il dizionario che conterrà i valori di yaw --> necessario per versione con target in assi body --> sarà nella forma {'traiettoria1': {'comb1': [], 'comb2': []...}, ...}

    # ======================================================
    #            ESTRAZIONE DATI DA FILE CSV
    # ======================================================

    # Funzione interna in grado di generare un dizionario contenente le combinazioni di simulazione utilizzate partendo dal file di testo di riferimento
    def config_txt_analysis(self, file_config):

        try:

            print(f"\n    Analisi file di configurazione per estrazione dati associati alle missioni in corso:")

            with open(file_config, "r") as file:

                for line in file:

                    line = line.strip(": \n")   # Si eliminano tutti gli spazi, il carattere ":" (dove presente) e l'invio al termine della linea analizzata
                    line = line.lstrip(" - ")   # Si eliminano gli spazi e il segno "-" all'inizio della linea analizzata
                    line = line.split(" ")      # Si fa in modo di trasformare il testo di ogni linea in una lista di stringhe --> separatore "spazio" per le intestazioni del tipo "Traiettoria 1:"

                    # Se il primo elemento della linea è la parola traiettoria si sta cambiando missione, altrimenti si sta analizzando una specifica configurazione
                    if line[0] == "Traiettoria":

                        # Si inizializza la lista di configurazioni associata alla traiettoria
                        traj_number = line[1]
                        if traj_number not in self.config_matrix:
                            self.config_matrix[traj_number] = []
                    else:

                        if line[0] != '':
                            self.config_matrix[traj_number].append(line[0])  # Si aggiunge alla lista della traiettoria la stringa con la combinazione scenario ambientale/operativo

            print(f"      Dizionario contenente la matrice delle configurazioni delle varie missioni generata correttamente.")

        except FileNotFoundError:
            raise FileNotFoundError(f"      [ERROR] Il {file_config} non è stato trovato. Ricontrollare il percorso del file.") from None

        except Exception as e:
            print(f"      [WARNING] Errore nella lettura del file di testo {file_config} --> {e}")

        return self

    # Funzione interna che permette di eliminare dal file di telemetria in ingresso tutti i caratteri non numerici dalle colonne dei dati
    def dataframe_cleaning(self, mission_dataframe, trajectory, combination):

        try:

            # Colonne su cui applicare la pulizia (v1, v2, ..., v8)
            cols_names = [f'v{i}' for i in range(1, 9) if f'v{i}' in mission_dataframe.columns]

            # Colonna del dataframe associata al nome oggetto di analisi
            cols = mission_dataframe[cols_names]

            # Si salvano in una maschera booleana le posizioni in cui ci sono valori NaN per lo slice di dataframe
            nan_mask = cols.isna()

            # Si puliscono le celle tramite il modulo Regular Expression --> si eliminano tutti i caratteri che non siano un "-", un ".", un "e" (per numeri in notazione scientifica) o con una cifra da 0 a 9
            clean_cols = cols.astype(str).replace(r'[^-0-9.eE]', '', regex=True)

            # Si applica la maschera booleana alla struttura pulita --> elimina gli elementi True, che corrispondono ai valori iniziali NaN o alle celle diventate vuote dopo la sostituzione
            clean_cols = clean_cols.mask(nan_mask | (clean_cols == ''))

            # Si effettua la conversione da stringa a valore numerico di ogni cella --> i valori tagliati dalla maschera booleana o quelli non convertibili diventano NaN (per effetto di coerce)
            mission_dataframe[cols_names] = clean_cols.apply(pd.to_numeric, errors='coerce')

        except Exception as e:
            self.warn_count += 1
            print(f"      [WARNING] Errore nel processo di pulizia del dataframe associato alla missione {trajectory} - {combination} --> {e}")
            mission_dataframe = pd.DataFrame()

        return mission_dataframe

    # Funzione per il trattamento dei file .csv prodotti dalla simulazione --> si unificano i dati DVL e INS se separati e si genera un unico dizionario globale con i dataframe di tutte le missioni
    def csv_analysis(self, file_config, RAW_DF_DIR):

        # -----------------------------------------------------
        #            UNIFICAZIONE E ANALISI FILE CSV
        # -----------------------------------------------------

        # Inizializzazione del dizionario con le configurazioni per ogni missione
        self.config_txt_analysis(file_config)

        # Inizializzazione del dizionario in cui si immagazzineranno i dataframe
        dataframes_dict = {}

        # Si itera su ogni traiettoria simulata --> l'elemento config_list è una lista di stringhe contenenti la coppia configurazione ambientale/operativa del drone in simulazione
        for trajectory, config_list in self.config_matrix.items():

            print(f'\n    Analisi file csv per traiettoria {trajectory} in corso:')

            # Si definisce la cartella di riferimento
            INPUT_FOLDER_PATH = os.path.join(RAW_DF_DIR, f'Telemetria_traiettoria_{trajectory}')

            # Si inizializza il dizionario interno associato alla singola missione
            if trajectory not in dataframes_dict:
                dataframes_dict[trajectory] = {}

            self.warn_count = 0
            for combination in config_list:

                # Se la missione è la 0 si evita l'unificazione e si procede con la traiettoria successiva --> ha già un solo file di telemetria per configurazione
                if trajectory == "0":

                    telemetry_file_name = os.path.join(INPUT_FOLDER_PATH, f'M{combination}.csv')

                    try:

                        # noinspection argument-list
                        mission_dataframe = pd.read_csv(telemetry_file_name)

                        # Check di verifica sul DataFrame di missione vuoto già al momento dell'estrazione --> si segnala ma per il momento non si fa gestisce appositamente
                        if mission_dataframe.empty:
                            print(f"      [WARNING] Il DataFrame associato alla missione {trajectory} - {combination} risulta essere vuoto al momento dell'estrazione dati. Ricontrollare il file csv di origine.")
                            self.warn_count += 1
                            mission_dataframe = pd.DataFrame()

                        dataframes_dict[trajectory][combination] = mission_dataframe

                    except FileNotFoundError:
                        dataframes_dict[trajectory][combination] = pd.DataFrame()
                        self.warn_count += 1
                        print(f'      [WANRING] File di telemetria per la missione {trajectory} - {combination} non trovato.')
                        continue

                    except DtypeWarning:
                        mission_dataframe = pd.read_csv(telemetry_file_name, low_memory=False)
                        dataframes_dict[trajectory][combination] = mission_dataframe
                        self.warn_count += 1
                        print(f'      [WARNING] Il file di telemetria per la missione {trajectory} - {combination} contiene valori di tipo misto (problema opportunamente corretto dopo).')

                    except Exception as e:
                        dataframes_dict[trajectory][combination] = pd.DataFrame()
                        self.warn_count += 1
                        print(f'      [WARNING] Errore nel processo di analisi ed estrazione dati dal file di telemetria per la missione {trajectory} - {combination} --> {e}')
                        continue

                else:

                    # Si definiscono i nomi che identificano i file csv di iterazione
                    DVL_file_name = f'Telemetria_DVL_missione_{trajectory}_{combination}.csv'
                    INS_file_name = f'Telemetria_INS_missione_{trajectory}_{combination}.csv'

                    # Si definiscono i percorsi complessivi
                    DVL_csv = os.path.join(INPUT_FOLDER_PATH, DVL_file_name)
                    INS_csv = os.path.join(INPUT_FOLDER_PATH, INS_file_name)

                    try:

                        # Si leggono i dati contenuti nei due file tramite pandas e si generano due dataframe separati
                        DVL_dataframe = pd.read_csv(DVL_csv)
                        INS_dataframe = pd.read_csv(INS_csv)

                        if DVL_dataframe.empty or INS_dataframe.empty:
                            print(f"      [WARNING] Il DataFrame associato alla missione {trajectory} - {combination} risulta essere vuoto al momento dell'estrazione dati. Ricontrollare il file csv di origine.")
                            self.warn_count += 1
                            dataframes_dict[trajectory][combination] = pd.DataFrame()
                            continue

                        else:

                            # Si unificano i dataframe tramite concatenazione e li si ordina per timestamp crescente
                            mission_dataframe = pd.concat([DVL_dataframe, INS_dataframe], axis=0, ignore_index=True)        # Con axis=0 si impone di impilare i dataframe e non affiancarli mentre con ignore_index=True si unifica l'indice
                            mission_dataframe = mission_dataframe.sort_values('timestamp', ignore_index=True)                    # Si resetta l'indice dopo aver eseguito il sort

                            dataframes_dict[trajectory][combination] = mission_dataframe

                    except FileNotFoundError:
                        dataframes_dict[trajectory][combination] = pd.DataFrame()
                        self.warn_count += 1
                        print(f'      [WANRING] File di telemetria per la missione {trajectory} - {combination} non trovato.')
                        continue

                    except DtypeWarning:
                        DVL_dataframe = pd.read_csv(DVL_csv, low_memory=False)
                        INS_dataframe = pd.read_csv(INS_csv, low_memory=False)
                        mission_dataframe = pd.concat([DVL_dataframe, INS_dataframe], axis=0, ignore_index=True)
                        mission_dataframe = mission_dataframe.sort_values('timestamp', ignore_index=True)
                        dataframes_dict[trajectory][combination] = mission_dataframe
                        self.warn_count += 1
                        print(f'      [WARNING] Il file di telemetria della missione {trajectory} - {combination} contiene valori di tipo misto (problema opportunamente corretto dopo).')

                    except Exception as e:
                        dataframes_dict[trajectory][combination] = pd.DataFrame()
                        self.warn_count += 1
                        print(f'      [WARNING] Errore nel processo di unificazione e estrazione dati dai file di telemetria per la missione {trajectory} - {combination} --> {e}')
                        continue

            print(f"      Unificazione file csv per la traiettoria {trajectory} completata con {self.warn_count} warnings.")

        # -----------------------------------------------------
        #      GENERAZIONE DIZIONARIO DATAFRAME GLOBALE
        # -----------------------------------------------------

        # Si itera su ogni missione presente all'interno del dizionario
        for trajectory, mission_dict in dataframes_dict.items():

            print(f'\n    Estrazione dati di telemetria per missioni traiettoria {trajectory} in corso:')

            # Si salva il dataframe all'interno di un dizionario assegnandola alla singola missione
            if trajectory not in self.raw_dataset:
                self.raw_dataset[trajectory] = {}

            self.warn_count = 0
            for combination, mission_dataframe in mission_dict.items():

                # Check sul Dataframe --> se è vuoto c'è stato un problema nella fase di unificazione ed estrazione dei dati --> si segnala la missione nella lista di quelle non considerate
                if mission_dataframe.empty:
                    self.raw_dataset[trajectory][combination] = pd.DataFrame()
                    if (trajectory, combination) not in self.empty_missions_list:
                        self.empty_missions_list.append((trajectory, combination))
                    continue

                # Si ripulisce il dataframe eliminando eventuali caratteri non numerici (problema dati misti) e gli spazi associati a ogni stringa (per uniformità)
                mission_dataframe = self.dataframe_cleaning(mission_dataframe, trajectory, combination)

                # Si verifica che il dataframe sia rimasto non vuoto --> altrimenti c'è stato un problema nella pulizia del dataframe e si passa alla missione successiva --> si segnala la missione nell'apposita lista
                if mission_dataframe.empty:
                    self.raw_dataset[trajectory][combination] = pd.DataFrame()
                    if (trajectory, combination) not in self.empty_missions_list:
                        self.empty_missions_list.append((trajectory, combination))
                    continue

                try:

                    # Si trasforma ogni cella associata al nome del sensore in stringa (per sicurezza) e si eliminano eventuali spazi o caratteri speciali
                    mission_dataframe['nome'] = mission_dataframe['nome'].str.strip()

                    # Si converte la colonna timestamp del DataFrame in tempo effettivo, con formato orario classico 12:12:12:200, tramite pandas
                    mission_dataframe['timestamp'] = pd.to_datetime(mission_dataframe['timestamp'], unit='s')

                    # Si itera su ogni elemento presente all'interno del dizionario di nomenclatura
                    parts: list[pd.DataFrame] = []
                    for sensor_name, columns_name in self.data_labels.items():

                        # Si crea un sottoinsieme contenente tutte le righe del file .csv in cui compare il nome del sensore di iterazione (si usa .copy() per non modificare file originale)
                        sensor_data = mission_dataframe[mission_dataframe['nome'] == sensor_name].copy()

                        # Si sostituiscono i nomi generici originali (v1, v2...) con i nomi definiti nel dizionario per il sensore di iterazione
                        for i, new_name in enumerate(columns_name):
                            orig_col = f'v{i + 1}'
                            sensor_data = sensor_data.rename(columns={orig_col: new_name})

                        # Si aggiorna la sezione di dataframe associata a quelle colonne
                        sensor_data = sensor_data[['timestamp'] + columns_name]

                        parts.append(sensor_data)

                    # Si concatenano le sezioni del dataframe definite per ogni sensore e si riordinano le misurazioni in ordine temporale crescente
                    new_mission_dataframe = pd.concat(parts, axis=0, ignore_index=True)
                    new_mission_dataframe = new_mission_dataframe.sort_values('timestamp', ignore_index=True)

                    self.raw_dataset[trajectory][combination] = new_mission_dataframe

                except Exception as e:
                    self.raw_dataset[trajectory][combination] = pd.DataFrame()
                    if (trajectory, combination) not in self.empty_missions_list:
                        self.empty_missions_list.append((trajectory, combination))
                    self.warn_count += 1
                    print(f'      [WARNING] Errore nel processo di formattazione del dataframe per la missione {trajectory} - {combination} (missione non considerata) --> {e}')
                    continue

            print(f'      I dataframe globali per la traiettoria {trajectory} sono stati generati correttamente, al netto di {self.warn_count} nuovi warnings rilevati (le eccezioni corrispondono a DataFrame vuoti nel dizionario).')

        return self

    # ======================================================
    #                PROCESSING DATAFRAMES
    # ======================================================

    # Funzione che permette di effettuare la conversione inversa b
    def body_to_NED(self, pos_estimate, t_iteration, trajectory, combination):

        #
        yaw_rad = self.yaw_dict[trajectory][combination][t_iteration+1]
        X_body = pos_estimate[:, 0]
        Y_body = pos_estimate[:, 1]

        Delta_N_estimate = X_body * np.cos(yaw_rad) - Y_body * np.sin(yaw_rad)
        Delta_E_estimate = X_body * np.sin(yaw_rad) + Y_body * np.cos(yaw_rad)

        NED_pos_estimate = torch.stack([Delta_E_estimate, Delta_N_estimate], dim=1)

        return NED_pos_estimate

    # Funzione interna che permette di trasformare le coordinate del drone da valori NED locale ad assi body XY
    def NED_to_body(self, processing_method, trajectory, combination):

        try:

            # Si definisce il dataframe di iterazione partendo da quello contenuto all'interno del dizionario globale (per semplicità di notazione)
            dataframe_GPS = pd.DataFrame()
            dataframe_IMU = pd.DataFrame()

            # Se il sotto-dizionario associato alla missione risulta vuoto (problemi nelle fasi precedenti) si salva il DataFrame resampled come vuoto e si esce subito dalla funzione (si potrebbe eliminare avendo il salto di missione nella funzione principale)
            if processing_method == 'resampling':

                if not self.sensors_divided_dataset[trajectory][combination]:
                    return self
                dataframe_GPS = self.sensors_divided_dataset[trajectory][combination]['GPS'].copy()
                dataframe_IMU = self.sensors_divided_dataset[trajectory][combination]['IMU'].copy()

            elif processing_method == 'interpolazione':
                dataframe_GPS = self.interpolated_dataset[trajectory][combination].copy()
                dataframe_IMU = self.interpolated_dataset[trajectory][combination][['timestamp', 'Pitch [deg]', 'Yaw [deg]']].copy()

            if not dataframe_GPS.empty and not dataframe_IMU.empty:

                # Si verifica che le colonne interessate siano presenti --> nomi dati in formattazione_csv
                if 'Delta_East [m]' in dataframe_GPS.columns and 'Delta_North [m]' in dataframe_GPS.columns:

                    if 'Yaw [deg]' in dataframe_IMU.columns and 'Pitch [deg]' in dataframe_IMU.columns:

                        # Si converte il valore dello yaw e del pitch preso per ogni istante in radianti
                        gps_mask = dataframe_IMU['timestamp'].isin(dataframe_GPS['timestamp'])      # Maschera booleana --> True nei timestamp che sono presenti anche nel sotto-dataframe associato ai soli valori GPS (quello a frequenza minore)
                        yaw_deg_values = dataframe_IMU.loc[gps_mask, 'Yaw [deg]'].to_numpy()
                        yaw_rad = np.radians(yaw_deg_values)

                        # Si salva il vettore yaw se la missione è di test --> per effettuare poi la riconversione della posizione
                        if trajectory not in self.yaw_dict:
                            self.yaw_dict[trajectory] = {}
                        self.yaw_dict[trajectory][combination] = yaw_rad

                        # Si richiamano i valori di spostamento relativo
                        Delta_East = dataframe_GPS['Delta_East [m]'].to_numpy()
                        Delta_North = dataframe_GPS['Delta_North [m]'].to_numpy()

                        # Si effettua la trasformazione in assi body
                        dataframe_GPS['X_body_ist [m]'] = Delta_North * np.cos(yaw_rad) + Delta_East * np.sin(yaw_rad)
                        dataframe_GPS['Y_body_ist [m]'] = -Delta_North * np.sin(yaw_rad) + Delta_East * np.cos(yaw_rad)

                        # Si salvano le modifiche all'interno del dataframe originale
                        if processing_method == 'resampling':
                            self.sensors_divided_dataset[trajectory][combination]['GPS'] = dataframe_GPS
                        elif processing_method == 'interpolazione':
                            self.interpolated_dataset[trajectory][combination] = dataframe_GPS

                    else:
                        self.warn_count += 1
                        print(f"      [WARNING] Non trovata nessuna colonna con nome 'Yaw [deg]' o 'Pitch [deg]' nel dataframe della missione {trajectory} - {combination}.")

                else:
                    self.warn_count += 1
                    print(f"      [WARNING] Non trovata nessuna colonna con nome 'Delta_East [m]' o 'Delta_North [m]' nel dataframe della missione {trajectory} - {combination}.")

            else:
                self.warn_count += 1
                print(f"      [WARNING]  Il dataframe della missione {trajectory} - {combination} risulta vuoto.")

        except KeyError:
            raise KeyError(f"      [ERROR] Errore nella conversione delle coordinate NED -> Body per la missione {trajectory} - {combination}. Ricontrollare la corrispondenza delle etichette usate.") from None

        except Exception as e:
            self.warn_count += 1
            print(f"      [WARNING] Errore nella trasformazione delle coordinate NED -> Body per la missione {trajectory} - {combination} --> {e}")

        return self

    # Funzione interna che permette di trasformare le coordinate del drone da valori UTM ad assi NED
    def UTM_to_NED(self, processing_method, trajectory, combination):

        try:

            # Si definisce il dataframe da modificare in base al metodo di processing del dataframe utilizzato
            dataframe = pd.DataFrame()

            # Se il sotto-dizionario associato alla missione risulta vuoto (problemi nelle fasi precedenti) si salva il DataFrame resampled come vuoto e si esce subito dalla funzione (si potrebbe eliminare avendo il salto di missione nella funzione principale)
            if processing_method == 'resampling':

                if not self.sensors_divided_dataset[trajectory][combination]:
                    return self
                dataframe = self.sensors_divided_dataset[trajectory][combination]['GPS'].copy()

            elif processing_method == 'interpolazione':
                dataframe = self.interpolated_dataset[trajectory][combination].copy()

            if not dataframe.empty:

                # Si verifica che le colonne interessate siano presenti --> nomi dati in formattazione_csv
                if 'UTM_East [m]' in dataframe.columns and 'UTM_North [m]' in dataframe.columns:

                    # Si definiscono i valori iniziali delle coordinate UTM
                    east0 = dataframe['UTM_East [m]'].dropna().iloc[0]
                    north0 = dataframe['UTM_North [m]'].dropna().iloc[0]

                    # Si sottrae a ogni valore quello iniziale --> si ottengono così spostamenti in metri rispetto al punto iniziale, a prescindere di dove questo sia
                    dataframe['NED_East [m]'] = dataframe['UTM_East [m]'] - east0
                    dataframe['NED_North [m]'] = dataframe['UTM_North [m]'] - north0

                    # Si calcolano le differente per ogni step temporale da fornire alla rete come input
                    delta_east = dataframe['NED_East [m]'].diff()
                    delta_north = dataframe['NED_North [m]'].diff()

                    # Si imposta il primo spostamento a 0 --> altrimenti sarebbe NaN --> non si usa il .fillna(0) per evitare di trasformare anche i NaN interni al dataframe in 0
                    delta_east.iloc[0] = 0
                    delta_north.iloc[0] = 0

                    # Si aggiunge la colonna degli spostamenti al dataframe originale
                    dataframe['Delta_East [m]'] = delta_east
                    dataframe['Delta_North [m]'] = delta_north

                    # Si salvano le modifiche all'interno del dataframe originale
                    if processing_method == 'resampling':
                        self.sensors_divided_dataset[trajectory][combination]['GPS'] = dataframe
                    elif processing_method == 'interpolazione':
                        self.interpolated_dataset[trajectory][combination] = dataframe

                else:
                    self.warn_count += 1
                    print(f"      [WARNING] Non trovata nessuna colonna con nome 'UTM_East' o 'UTM_North' nel dataframe della missione {trajectory} - {combination}.")

            else:
                self.warn_count += 1
                print(f"      [WARNING] Il dataframe per la missione {trajectory} - {combination} risulta vuoto.")

        except KeyError:
            raise KeyError(f"      [ERROR] Errore nella conversione delle coordinate NED -> Body per la missione {trajectory} - {combination}. Ricontrollare la corrispondenza delle etichette usate.")

        except Exception as e:
            self.warn_count += 1
            print(f"      [WARNING] Errore nella trasformazione delle coordinate UTM -> NED per la missione {trajectory} - {combination} --> {e}")

        return self

    # Funzione interna in grado di ricevere in input la missione di riferimento traiettoria-combinazione e il dizionario con i dataframe per ogni sensore e produrre in output un dataframe a passo temporale uniforme
    def dataframe_resampling(self, trajectory, combination):

        try:

            # Se il sotto-dizionario associato alla missione risulta vuoto (problemi nelle fasi precedenti) si salva il DataFrame resampled come vuoto e si esce subito dalla funzione (si potrebbe eliminare avendo il salto di missione nella funzione principale)
            if not self.sensors_divided_dataset[trajectory][combination]:
                self.resampled_dataset[trajectory][combination] = pd.DataFrame()
                return self

            # Si inizializza il dataframe di output (comune a tutti i sensori) come il dataframe legato al solo DVL --> questo fornisce il riferimento temporale, avendo la frequenza di aggiornamento maggiore
            resampled_dataframe = self.sensors_divided_dataset[trajectory][combination]['DVL']

            # Si itera su ogni sensore presente all'interno del dizionario prodotto in precedenza --> se anche il dizionario fosse vuoto lo salterebbe non avendo items()
            for sensor_name, sensor_dataframe in self.sensors_divided_dataset[trajectory][combination].items():

                # Si effettua l'operazione di merge basata sui timestamp dei vari blocchi creati --> si impostano a NaN i valori delle righe che non hanno corrispondenza nel DataFrame di base (primo argomento funzione)
                if sensor_name != 'DVL':
                    resampled_dataframe = pd.merge(resampled_dataframe, sensor_dataframe, on='timestamp', how='outer')

            # Si riordina il dataframe prodotto secondo il timestamp, per maggiore sicurezza, creando anche un nuovo indice
            resampled_dataframe = resampled_dataframe.sort_values('timestamp', ignore_index=True)

            # Si aggiunge il dataframe generato per la missione al dizionario complessivo
            self.resampled_dataset[trajectory][combination] = resampled_dataframe

        except Exception as e:
            self.warn_count += 1
            print(f"      [WARNING] Errore nel processo di resampling per la missione {trajectory} - {combination} --> {e}")
            self.resampled_dataset[trajectory][combination] = pd.DataFrame()

        return self

    # Funzione incaricata di analizzare i dataframe di tutte le missioni per generare dei dataframe contenenti solo le colonne di ogni blocco di sensori da usare per addestramento
    def raw_dataframes_processing(self, raw_dataset, sensors_frequencies):

        # -----------------------------------------------------
        #             INIZIO PROCESSING DATABASE
        # -----------------------------------------------------

        # Si itera per ogni elemento contenuto nel dizionario separando il nome del foglio (= nome_missione) e il dataframe associato
        for trajectory, combinations_dict in raw_dataset.items():

            print(f'\n    Analisi dei dataframe associati alla traiettoria {trajectory} in corso:')

            # Si crea il dizionario associato alla singola traiettoria all'interno del dizionario globale, che contiene tutti i dataframe trattati (se non presente)
            if trajectory not in self.sensors_divided_dataset:
                self.sensors_divided_dataset[trajectory] = {}

            # Si crea il dizionario associato alla singola traiettoria all'interno del dizionario globale, che contiene tutti i dataframe trattati (se non presente)
            if trajectory not in self.resampled_dataset:
                self.resampled_dataset[trajectory] = {}

            self.warn_count = 0
            for combination, mission_dataframe in combinations_dict.items():

                # Se c'è stato un problema nella csv_analysis si salta l'analisi della missione e si inizializzano a dizionario nullo e Dataframe vuoto gli elementi associati nei rispettivi dizionari
                if mission_dataframe.empty:
                    self.sensors_divided_dataset[trajectory][combination] = {}
                    self.resampled_dataset[trajectory][combination] = pd.DataFrame()
                    continue

                # Si inizializzano le liste necessarie al trattamento del dataframe di missione
                df_blocks_list = []                 # Lista che conterrà il dataframe di missione ridotto ai soli parametri necessari e suddiviso in blocchi (uno per sensore)
                t_start_list = []                   # Lista che conterrà i timestamp di inizio misurazioni di ogni sensore
                t_end_list = []                     # Lista che conterrà i timestamp di fine misurazioni di ogni sensore

                # Si crea il dizionario interno associato alla singola missione all'interno del dizionario globale, che contiene tutti i dataframe trattati (se non presente)
                if combination not in self.sensors_divided_dataset[trajectory]:
                    self.sensors_divided_dataset[trajectory][combination] = {}

                # -----------------------------------------------------
                #        DEFINIZIONE LIMITI TEMPORALI DATAFRAMES
                # -----------------------------------------------------

                # Si itera su ogni blocco di sensori individuato per definire istante di inizio e fine di ognuno
                try:
                    for sensor_block_name, sensor_block_cols in self.sensors_labels_dict.items():

                        # Si crea un sottoinsieme del dataframe completo originale che contenga solo le colonne del blocco di iterazione --> si eliminano le righe in cui sono presenti valori NaN (utile per definizione istante iniziale)
                        dataframe_copy = mission_dataframe[sensor_block_cols].dropna(how='any')

                        # Si riordinano i valori in base al timestamp e lo si salva nella lista complessiva
                        dataframe_copy = dataframe_copy.sort_values('timestamp')
                        df_blocks_list.append(dataframe_copy)

                        # Calcolo istante iniziale e conclusivo del dataframe
                        t_start_list.append(dataframe_copy['timestamp'].min())
                        t_end_list.append(dataframe_copy['timestamp'].max())

                    # Si selezionano gli istanti di inizio e fine del dataframe aggiornato --> usati ceil e floor per arrotondare in modo tale da ridurre i NaN all'inizio (se l'approssimazione prendesse ad esempio un .800 per un .834 di misurazione)
                    t_start_dataframe = max(t_start_list).ceil(self.freq)        # Il dataframe inizia dal valore più alto tra gli istanti iniziali dei singoli blocchi --> così non occorre ipotizzare grandezze con metodo backward
                    t_end_dataframe = min(t_end_list).floor(self.freq)           # Il dataframe finisce con il valore più basso tra gli istanti finali dei singoli blocchi --> così riduco il numero di stati ipotizzati (ma solitamente è GPS a finire prima)

                    # Si determina l'istante finale effettivo del GPS a seguito dell'arrotondamento con griglia --> sarà questo il riferimento per tutte le altre griglia
                    GPS_freq = sensors_frequencies['GPS']
                    t_end_GPS = pd.date_range(start=t_start_dataframe, end=t_end_dataframe, freq=f'{(1/GPS_freq)*1000}ms').max()

                except KeyError:
                    raise KeyError(f"      [ERROR] Ci sono chiavi associate ai sensori errate per la traiettoria {trajectory}. Ricontrollare la corrispondenza delle etichette usate.") from None

                # -----------------------------------------------------
                #           MERGE SU GRIGLIA TEMPORALE COMUNE
                # -----------------------------------------------------

                # Si itera contemporaneamente sulla lista dei dataframe per sensori e sulle tuple dei blocchi per fare effettivamente il resampling
                sensors_dataframes = {}
                mission_failed = False
                for sensor_block_dataframe, (sensor_block_name, sensor_block_cols) in  zip(df_blocks_list, self.sensors_labels_dict.items()):

                    try:

                        # Check sulla variabile booleana --> se c'è già stato un errore per un sensore è inutile analizzare anche gli altri che verranno scartati ugualmente
                        if mission_failed:
                            continue

                        frequenza = sensors_frequencies[sensor_block_name]

                        # Si genera la griglia temporale con passo uniforme associata al blocco di sensori --> segue la frequenza dei dati
                        base_grid = pd.DataFrame({'timestamp': pd.date_range(start=t_start_dataframe, end=t_end_GPS, freq=f'{(1/frequenza)*1000}ms')})

                        # Si effettua il merge tra le misurazioni del sensore considerato e la griglia temporale --> usato metodo backward per garantire una maggiore attinenza con misurazioni real-time sul drone
                        if sensor_block_name == 'GPS':
                            sensor_block_dataframe = pd.merge_asof(base_grid, sensor_block_dataframe, on='timestamp', direction='nearest')
                        else:
                            sensor_block_dataframe = pd.merge_asof(base_grid, sensor_block_dataframe, on='timestamp', direction='backward')

                        # Si aggiunge il dataframe relativo al singolo blocco di sensori considerati al dizionario locale
                        sensors_dataframes[sensor_block_name] = sensor_block_dataframe

                    except Exception as e:
                        self.warn_count += 1
                        mission_failed = True
                        print(f"      [WARNING] Errore nella fase di unificazione griglia temporale per il blocco sensori {sensor_block_name} nella missione {trajectory} - {combination} (l'intera missione verrà scartata)--> {e}")
                        continue

                # Si aggiorna il dizionario scomposto globale unicamente se tutti i sensori presenti sono stati analizzati correttamente --> altrimenti nascerebbero problemi di dimensionalità delle batch con la rete neurale --> si effettua, inoltre, un continue passando immediatamente alla missione successiva
                if mission_failed:
                    self.sensors_divided_dataset[trajectory][combination] = {}
                    self.resampled_dataset[trajectory][combination] = pd.DataFrame()
                    if (trajectory, combination) not in self.empty_missions_list:
                        self.empty_missions_list.append((trajectory, combination))
                    continue
                else:
                    self.sensors_divided_dataset[trajectory][combination] = sensors_dataframes

                # -----------------------------------------------------
                #              CONVERSIONE COORDINATE UTM
                # -----------------------------------------------------

                self.UTM_to_NED('resampling', trajectory, combination)
                self.NED_to_body('resampling', trajectory, combination)

                # -----------------------------------------------------
                #            RESAMPLING IN DATAFRAME UNICO
                # -----------------------------------------------------

                self.dataframe_resampling(trajectory, combination)

                # Check finale su eventuali problemi che si sono verificati in precedenza --> se sono vuoti salvo la missione nel dizionario che tiene conto degli errori
                if self.resampled_dataset[trajectory][combination].empty or not self.sensors_divided_dataset[trajectory][combination]:
                    if (trajectory, combination) not in self.empty_missions_list:
                        self.empty_missions_list.append((trajectory, combination))

            print(f'      Analisi delle missioni associate alla {trajectory} completata con {self.warn_count} nuovi warnings rilevati.')

        return self

    # Funzione incaricata di generare il dizionario dei dataframe per ogni missione con dati trattati tramite interpolazione --> parte dal dataframe puro
    def dataframe_interpolation(self, raw_dataset):

        # -----------------------------------------------------
        #             INIZIO PROCESSING DATABASE
        # -----------------------------------------------------

        # Si itera per ogni elemento contenuto nel dizionario separando il nome del foglio (= nome_missione) e il dataframe associato
        for trajectory, combinations_dict in raw_dataset.items():

            print(f'\n    Interpolazione dei dataframe associati alla traiettoria {trajectory} in corso:')

            # Si crea il dizionario associato alla singola traiettoria all'interno del dizionario globale, che contiene tutti i dataframe trattati (se non presente)
            if trajectory not in self.interpolated_dataset:
                self.interpolated_dataset[trajectory] = {}

            self.warn_count = 0
            for combination, mission_dataframe in combinations_dict.items():

                try:

                    # Se il DataFrame globale risulta vuoto (problema nella csv_analysis) si salta l'analisi e si impone la presenza di un DataFrame interpolato vuoto --> non si aggiorna il counter del warning perché non è un vero problema di interpolazione
                    if mission_dataframe.empty:
                        self.interpolated_dataset[trajectory][combination] = pd.DataFrame()
                        continue

                    # Si inizializza una copia del dataframe originale e si imposta come indice la colonna dei timestamp --> utile poiché usando il metodo di interpolazione lineare si tiene conto anche di misurazioni non equispaziate
                    interpolated_dataframe = mission_dataframe.set_index('timestamp')

                    # Si effettua un'operazione di unwrap delle grandezze angolari --> in questo modo si evitano problemi per quanto riguarda il passaggio da 0 a 360 e viceversa, che l'interpolazione non gestisce in maniera continua
                    IMU_cols = ['Roll [deg]', 'Pitch [deg]', 'Yaw [deg]']
                    IMU_mask = interpolated_dataframe[IMU_cols].notna().all(axis=1)
                    interpolated_dataframe.loc[IMU_mask, IMU_cols] = np.unwrap(interpolated_dataframe.loc[IMU_mask, IMU_cols].to_numpy(), period=360, axis=0)

                    # Si effettua l'interpolazione lineare
                    interpolated_dataframe = interpolated_dataframe.interpolate(method='time', limit_area='inside')

                    # Si scalano le misurazioni angolari per stare nell0intervallo 0-360 classico --> si applica solo allo yaw perché rollio e pitch hanno anche valori negativi, quindi quest'operazione potrebbe corrompere i normali valori
                    interpolated_dataframe['Yaw [deg]'] = interpolated_dataframe['Yaw [deg]'] % 360

                    # Si eliminano le righe della tabella in cui non sono presenti i dati di tutti i sensori contemporaneamente --> di solito gli ultimi ad avviarsi sono axisref e motorref
                    interpolated_dataframe.dropna(how='any', inplace=True)

                    # Si ripristina il timestamp come colonna e non come indice
                    interpolated_dataframe.reset_index(inplace=True)

                    # Si eliminano le colonne non utili (DVL_Lock, Quality e Zone per GPS)
                    interpolated_dataframe.drop(columns=['DVL_Lock', 'Mot_FW3 [%]', 'Mot_FW4 [%]', 'Zone', 'Quality'], inplace=True)

                    # Si aggiunge il dataframe creato al dizionario complessivo
                    self.interpolated_dataset[trajectory][combination] = interpolated_dataframe

                except KeyError:
                    raise KeyError(f"      [ERROR] Errore nel drop delle colonne non utili. Ricontrollare la corrispondenza delle etichette usate.") from None

                except Exception as e:
                    self.interpolated_dataset[trajectory][combination] = pd.DataFrame()
                    self.warn_count += 1
                    print(f"      [WARNING] Errore nell'interpolazione della missione {trajectory} - {combination} --> {e}")
                    continue

                # Si applicano le trasformazioni in assi NED e assi body per ottenere il dataframe completo
                self.UTM_to_NED('interpolazione', trajectory, combination)
                self.NED_to_body('interpolazione', trajectory, combination)

                # Si eliminano le colonne associate alla posizione UTM, ormai inutili
                try:
                    if self.interpolated_dataset[trajectory][combination].empty:
                        if (trajectory, combination) not in self.empty_missions_list:
                            self.empty_missions_list.append((trajectory, combination))
                        continue

                except KeyError:
                    raise KeyError(f"      [ERROR] Errore nel drop delle colonne non utili. Ricontrollare la corrispondenza delle etichette usate.") from None

            print(f"      Interpolazione dataframes associati alla traiettoria {trajectory} effettuata con {self.warn_count} nuovi warnings rilevati.")

        return self

    # ======================================================
    #            GESTIONE SALVATAGGIO DATAFRAMES
    # ======================================================

    # Funzione per il salvataggio del dataframe generato dalla funzione csv_analysis (nel formato di salvataggio opportuno)
    def save_raw_datasets_dict(self, formato, OUTPUT_FOLDER_PATH, output_file_path):

        # Se il formato è pickle si salva il dizionario globale dei dataframe per un uso futuro nella rete neurale
        if formato == 'pickle':

            print(f'\n    Salvataggio del file in formato pickle contenente il database in corso:')

            try:

                with open(output_file_path, 'wb') as f:
                    pickle.dump(self.raw_dataset, f)

                    print(f'      Salvataggio del dataframe in file {output_file_path} eseguito correttamente.')

            except Exception as e:
                print(f'      [WARNING] Errore nel salvataggio del dizionario contenente tutti i dataframe in formato pickle --> {e}')

        elif formato == 'excel':

            for trajectory, dataframes in self.raw_dataset.items():

                print(f'    Salvataggio del file in formato Excel per le missioni della traiettoria {trajectory} in corso:')

                try:

                    # Si genera un file Excel differente per ogni traiettoria
                    save_folder_path = os.path.join(OUTPUT_FOLDER_PATH, f'File_Excel/Traiettoria_{trajectory}')
                    os.makedirs(save_folder_path, exist_ok=True)
                    output_file_path = os.path.join(save_folder_path, f'Telemetria_{trajectory}_raw.xlsx')
                    with pd.ExcelWriter(output_file_path, engine='xlsxwriter') as writer:

                        for combination, dataframe in dataframes.items():

                            if dataframe.empty:
                                continue

                            # Si crea una copia del dataframe per evitare modifiche impattanti nel main
                            dataframe_copy = self.raw_dataset[trajectory][combination].copy()

                            # Formattazione per file Excel --> necessario creare una nuova colonna con i tempi per sostituire quella originale, che approssima male gli istanti di tempo rendendo l'analisi incomprensibile
                            dataframe_copy['timestamp'] = dataframe_copy['timestamp'].dt.strftime('%H:%M:%S.%f').str[:-3]

                            # Si definisce il nome del foglio della missione e si crea all'interno del file Excel di traiettoria
                            nome_foglio = f"Missione_{combination}"
                            dataframe_copy.to_excel(writer, index=False, sheet_name=nome_foglio)

                            # Si apre la zona di modifica
                            workbook = writer.book
                            worksheet = writer.sheets[nome_foglio]

                            # Definizione manuale dei colori per i blocchi
                            formato_dvl = workbook.add_format({'bg_color': '#D9EAD3', 'border': 1})     # Verde chiaro
                            formato_att = workbook.add_format({'bg_color': '#CFE2F3', 'border': 1})     # Blu chiaro
                            formato_dep = workbook.add_format({'bg_color': '#F4CCCC', 'border': 1})     # Rosso chiaro
                            formato_check = workbook.add_format({'bg_color': '#E8E8E8', 'border': 1})   # Scala grigi
                            formato_axis = workbook.add_format({'bg_color': '#DCF4EF', 'border': 1})    # Verde - turchese
                            formato_mot = workbook.add_format({'bg_color': '#FFF2CC', 'border': 1})     # Giallo chiaro
                            formato_GPS = workbook.add_format({'bg_color': '#FF8C00', 'border': 1})     # Dark orange

                            # Applicazione colori associati alle colonne divise per sensori
                            worksheet.set_column('A:A', 17)                     # Timestamp
                            worksheet.set_column('B:F', 17, formato_dvl)        # Blocco misure DVL
                            worksheet.set_column('G:I', 17, formato_att)        # Blocco misure attitude
                            worksheet.set_column('J:K', 17, formato_dep)        # Blocco misura profondità e rateo di discesa
                            #worksheet.set_column('L:Q', 17, formato_check)      # Blocco misure sensori di controllo come alt e pressione interna
                            worksheet.set_column('L:S', 17, formato_mot)        # Blocchi misure dei motor_ref
                            worksheet.set_column('T:Y', 17, formato_axis)       # Blocco misure axis_ref
                            worksheet.set_column('Z:AC', 19, formato_GPS)       # Blocchi misure del GPS

                            # Verifica della corretta scrittura della telemetria della missione analizzata
                            if nome_foglio in writer.sheets and len(dataframe_copy) > 0:
                                print(f'      La tabella in Excel per la missione {trajectory} - {combination} è stata generata correttamente con {len(dataframe_copy)} campioni.')
                            else:
                                print(f'      [ERRORE]: mancata generazione del foglio {nome_foglio}.\n')

                except Exception as e:
                    print(f'      [WARNING] Errore nel salvataggio del database su file Excel per  {trajectory} --> {e}\n')

    # Funzione che permette di gestire il salvataggio del Dataset elaborato con i vari possibili metodi
    def save_processed_dataset_dict(self, formato, OUTPUT_FOLDER_PATH, output_file_path, processing_method):

        # Se il formato è pickle si salva il dizionario globale dei dataframe per un uso futuro nella rete neurale
        if formato == 'pickle':

            print(f'\n    Salvataggio del file in formato pickle contenente il database elaborato in corso:')

            try:

                if processing_method == 'resampling':

                    with open(output_file_path, 'wb') as f:
                        pickle.dump(self.resampled_dataset, f)
                        print(f'      Salvataggio del dataframe resampled in file {output_file_path} eseguito correttamente.')

                elif processing_method == 'sensors_blocks':

                    with open(output_file_path, 'wb') as f:
                        pickle.dump(self.sensors_divided_dataset, f)
                        print(f'      Salvataggio del dataframe suddiviso per sensore in file {output_file_path} eseguito correttamente.')

                elif processing_method == 'interpolazione':

                    with open(output_file_path, 'wb') as f:
                        pickle.dump(self.interpolated_dataset, f)
                        print(f'      Salvataggio del dataframe interpolato in file {output_file_path} eseguito correttamente.')

                else:
                    print(f"      Il metodo inserito come argomento non è valido. Ricontrollare la chiamata alla funzione di salvataggio del dataset in formato pickle per {processing_method.upper()}.")
                    sys.exit()

            except Exception as e:
                print(f'      [WARNING] Errore nel salvataggio del dizionario contenente tutti i dataframe in formato pickle --> {e}')

        elif formato == 'excel':

            if processing_method == 'resampling':
                database = self.resampled_dataset
            elif processing_method == 'interpolazione':
                database = self.interpolated_dataset
            else:
                print(f"      Il metodo inserito come argomento non è valido. Ricontrollare la chiamata alla funzione di salvataggio del dataset in formato pickle per {processing_method.upper()}.")
                sys.exit()

            for trajectory, dataframes in database.items():

                print(f'\n    Salvataggio del file in formato Excel per le missioni della traiettoria {trajectory} trattate con resampling in corso:')

                try:

                    # Si genera un file Excel differente per ogni traiettoria
                    save_folder_path = os.path.join(OUTPUT_FOLDER_PATH, f'File_Excel/Traiettoria_{trajectory}')
                    os.makedirs(save_folder_path, exist_ok=True)
                    save_file_path = os.path.join(save_folder_path, f'Telemetria_{trajectory}_resampled.xlsx')
                    with pd.ExcelWriter(save_file_path, engine='xlsxwriter') as writer:

                        for combination, dataframe in dataframes.items():

                            if dataframe.empty:
                                continue

                            # Si crea una copia del dataframe per evitare modifiche impattanti nel main
                            dataframe_copy = self.resampled_dataset[trajectory][combination].drop(columns=['UTM_East [m]', 'UTM_North [m]'])

                            # Formattazione per file Excel --> necessario creare una nuova colonna con i tempi per sostituire quella originale, che approssima male gli istanti di tempo rendendo l'analisi incomprensibile
                            dataframe_copy['timestamp'] = dataframe_copy['timestamp'].dt.strftime('%H:%M:%S.%f').str[:-3]

                            # Si definisce il nome del foglio della missione e si crea all'interno del file Excel di traiettoria
                            nome_foglio = f"Missione_{combination}"
                            dataframe_copy.to_excel(writer, index=False, sheet_name=nome_foglio)

                            # Si apre la zona di modifica
                            workbook = writer.book
                            worksheet = writer.sheets[nome_foglio]

                            # Definizione manuale dei colori per i blocchi
                            formato_dvl = workbook.add_format({'bg_color': '#D9EAD3', 'border': 1})     # Verde chiaro
                            formato_att = workbook.add_format({'bg_color': '#CFE2F3', 'border': 1})     # Blu chiaro
                            formato_dep = workbook.add_format({'bg_color': '#F4CCCC', 'border': 1})     # Rosso chiaro
                            #formato_check = workbook.add_format({'bg_color': '#E8E8E8', 'border': 1})   # Scala grigi
                            formato_axis = workbook.add_format({'bg_color': '#DCF4EF', 'border': 1})    # Verde - turchese
                            formato_mot = workbook.add_format({'bg_color': '#FFF2CC', 'border': 1})     # Giallo chiaro
                            formato_GPS = workbook.add_format({'bg_color': '#FF8C00', 'border': 1})     # Dark orange

                            # Applicazione colori associati alle colonne divise per sensori
                            worksheet.set_column('A:A', 17)                 # Timestamp
                            worksheet.set_column('B:E', 17, formato_dvl)    # Blocco misure DVL
                            worksheet.set_column('F:H', 17, formato_att)    # Blocco misure attitude
                            worksheet.set_column('I:J', 17, formato_dep)    # Blocco misura profondità e rateo di discesa
                            #worksheet.set_column('K:L', 17, formato_check)  # Blocco misure sensori di controllo come alt e pressione interna
                            worksheet.set_column('K:P', 17, formato_mot)    # Blocchi misure dei motor_ref
                            worksheet.set_column('Q:V', 17, formato_axis)   # Blocco misure axis_ref
                            worksheet.set_column('W:AB', 19, formato_GPS)   # Blocchi misure del GPS

                            # Verifica della corretta scrittura della telemetria della missione analizzata
                            if nome_foglio in writer.sheets and len(dataframe_copy) > 0:
                                print(f'      La tabella in Excel per la missione {trajectory} - {combination} è stata generata correttamente con {len(dataframe_copy)} campioni.')
                            else:
                                print(f'      [ERRORE]: mancata generazione del foglio {nome_foglio}.\n')

                except Exception as e:
                    print(f'      [WARNING] Errore nel salvataggio del database su file Excel per  {trajectory} --> {e}\n')


    # ======================================================
    #         TRASFORMAZIONE DATAFRAMES IN TENSORI
    # ======================================================

    # Funzione interna che permette di gestire l'eliminazione delle colonne dal database in vista dell'uso sulla rete neurale
    @staticmethod
    def drop_columns(sensor_name, sensor_dataframe, data_config):

        sensor_dataframe = sensor_dataframe.drop(columns=['timestamp'], errors='ignore')

        cols_to_drop = []
        if sensor_name in data_config.keys():
            cols_to_drop = data_config[sensor_name]

        # Verifico che tutti i nomi associati alle misurazioni effettivamente facciano parte del dataset --> altrimenti si esce dal codice perché darebbe errore nell'esecuzione della rete per le dimensioni errate

        # Si eliminano le colonne non necessarie per il training --> il GPS va trattato separatamente perché ho solo un indicazione sul tipo di target così come l'IMU, che usa sempre tutti gli angoli ma cambia il formato
        if sensor_name == 'GPS':

            if data_config['target'] == 'NED':
                sensor_dataframe = sensor_dataframe.drop(columns=['UTM_North [m]', 'UTM_East [m]', 'NED_North [m]', 'NED_East [m]', 'X_body_ist [m]', 'Y_body_ist [m]'], errors='ignore')
            elif data_config['target'] == 'body':
                sensor_dataframe = sensor_dataframe.drop(columns=['UTM_North [m]', 'UTM_East [m]', 'NED_North [m]', 'NED_East [m]', 'Delta_East [m]', 'Delta_North [m]'], errors='ignore')
            else:
                print(f"      [ERROR] Chiave target non inserita correttamente. Ricontrollare nell'intestazione del main.")
                sys.exit()

        elif sensor_name == 'IMU':

            if data_config['IMU_format'] == 'deg':
                return sensor_dataframe
            elif data_config['IMU_format'] == 'sin/cos':
                yaw_rad = np.radians(sensor_dataframe['Yaw [deg]'])
                sensor_dataframe = sensor_dataframe.drop(columns=['Yaw [deg]'], errors='ignore')
                sensor_dataframe['Yaw_sin'] = np.sin(yaw_rad)
                sensor_dataframe['Yaw_cos'] = np.cos(yaw_rad)
            else:
                print(f"      [ERROR] Chiave IMU_format non inserita correttamente. Ricontrollare nell'intestazione del main.")
                sys.exit()

        else:
            sensor_dataframe = sensor_dataframe.drop(columns=cols_to_drop, errors='ignore')

        return sensor_dataframe

    # Funzione interna incaricata di calcolare il valore medio e la deviazione standard per ogni colonna appartenente a un blocco di sensori
    def compute_normalization_parameters(self, sensors_blocks_dataset, test_missions, data_config):

        # -----------------------------------------------------
        #         UNIFICAZIONE DATAFRAMES PER SENSORE
        # -----------------------------------------------------

        # Si itera su ogni elemento del dizionario di dataframe generato per i blocchi --> obiettivo è creare un dizionario che contiene una lista delle sezioni di dataframe di tutte le missioni per ogni sensore
        sensor_dataframes_list = {}
        for trajectory, mission_dict in sensors_blocks_dataset.items():

            self.warn_count = 0
            for combination, sensors_dict in mission_dict.items():

                # Check sulla presenza di un sotto-dizionario non vuoto associato alla missione --> altrimenti c'è stato un errore all'interno del processing --> si genera un tensore vuoto e si passa oltre senza gestirlo al momento
                if not sensors_dict:
                    continue

                # Si utilizza la missione per la definizione dei valori di normalizzazione solo per le missioni di training --> poi si applicano direttamente a quelle di test per garantire che la rete non abbia in alcun modo informazioni sulle misurazioni future nella fase di test
                if (trajectory, combination) not in test_missions:

                    for sensor_name, sensor_dataframe in sensors_dict.items():

                        # Si verifica di non avere già riscontrato un problema con il sensore in una missione precedente --> altrimenti si continua senza rieseguire l'analisi
                        if sensor_name in sensor_dataframes_list and sensor_dataframes_list[sensor_name] is None:
                            continue

                        try:

                            sensor_dataframe_copy = self.drop_columns(sensor_name, sensor_dataframe, data_config)

                            # Si aggiunge il dataframe per la missione e il nome del sensore associato a un apposito dizionario --> nella forma {'IMU': [], 'DVL': [], 'GPS': []}
                            if sensor_name not in sensor_dataframes_list:
                                sensor_dataframes_list[sensor_name] = []
                            sensor_dataframes_list[sensor_name].append(sensor_dataframe_copy)

                        except Exception as e:
                            self.warn_count += 1
                            print(f"    [WARNING] Errore nell'unificazione dei dataframe per sensore {sensor_name} --> {e}")
                            continue

        # -----------------------------------------------------
        #           CALCOLO PARAMETRI DI OGNI SENSORE
        # -----------------------------------------------------

        # Si itera ora sul nuovo dizionario --> un blocco di sensori alla volta in sostanza
        for sensor_name, dataframes_list in sensor_dataframes_list.items():

            if dataframes_list is not None:

                try:

                    # Si genera un dataframe unico unendo quelli di tutte le missioni contenuti nella lista senza la colonna 'timestamp' (non necessaria)
                    dataframe = pd.concat(dataframes_list)

                    # Si calcola il valore della media e della deviazione standard sulla totalità delle missioni considerate
                    mean_value = dataframe.mean().to_numpy(dtype=np.float32)           # Si usa .means() per la media, .values per convertire il tutto in valori numerici (array numpy)
                    std = dataframe.std().to_numpy(dtype=np.float32)                   # Si usa .std() per la deviazione, .values per convertire il tutto in valori numerici (array numpy)

                    # Si gestiscono separatamente le colonne con seno e coseno dello yaw --> non vanno normalizzate
                    for col_idx, col_name in enumerate(dataframe.columns):
                        if col_name in ['Yaw_sin', 'Yaw_cos']:
                            mean_value[col_idx] = 0.0
                            std[col_idx] = 1.0

                    # Si aggiorna il dizionario aggiungendo al blocco del sensore i valori trovati
                    self.normalization_parameters_dict[sensor_name] = {'media': mean_value, 'deviazione standard': std}

                    # Si estrae il valore di deviazione standard per verificare sia una misura valida
                    sigma = self.normalization_parameters_dict[sensor_name]['deviazione standard']

                    # Se la colonna del sensore dovesse avere problemi (std nulla o inferiore a una soglia minima) si genererebbero valori normalizzati enormi --> si impone quindi il valore di std = 1 (colonna rimane costante e non disturba la rete) --> utile soprattutto per il Roll che varia pochissimo in tutta la missione
                    degenerate_cols = ~np.isfinite(sigma) | (sigma < self.min_std)
                    if degenerate_cols.any():
                        print(f"    [WARNING] Blocco {sensor_name}: std inferiore a {self.min_std} per le colonne {list(dataframe.columns[degenerate_cols])} (valori: {sigma[degenerate_cols]}) --> usato sigma = 1 per queste colonne.")
                    sigma[degenerate_cols] = 1.0

                except Exception as e:
                    print(f"    [ERROR] Errore nel calcolo dei parametri e dei dataframe per sensore {sensor_name} --> {e} --> Impossibile continuare con l'analisi")
                    sys.exit()

        return self

    # Funzione incaricata di trasformare i dataframe definiti in tensori pytorch da fornire in input alla rete neurale
    def dataframe_to_tensor(self, sensors_blocks_dataset, test_missions, data_config):

        # Si richiama la funzione per generare i valori di media e deviazione standard per ogni blocco di missione --> salvati in un dizionario
        self.compute_normalization_parameters(sensors_blocks_dataset, test_missions, data_config)

        for trajectory, combinations_dict in sensors_blocks_dataset.items():

            # Si inizializza il dizionario interno associato a ogni traiettoria
            if trajectory not in self.pytorch_tensor_dict:
                self.pytorch_tensor_dict[trajectory] = {}

            print(f'\n    Creazione tensori pytorch per le missioni associate alla traiettoria {trajectory} in corso:')

            for combination, sensors_dict in combinations_dict.items():

                # Si inizializza il dizionario interno associato a ogni singola missione
                if combination not in self.pytorch_tensor_dict[trajectory]:
                    self.pytorch_tensor_dict[trajectory][combination] = {}

                # Check sulla presenza di un sotto-dizionario non vuoto associato alla missione --> altrimenti c'è stato un errore all'interno del processing --> si genera un tensore vuoto e si passa oltre senza gestirlo al momento
                if not sensors_dict:
                    self.pytorch_tensor_dict[trajectory][combination] = {}
                    continue

                self.warn_count = 0
                mission_failed = False
                first_encounter = True
                for sensor_name, sensor_dataframe in sensors_dict.items():

                    try:

                        # Se c'è stato un problema per un sensore si ignorano tutti gli altri in modo tale da avere il sotto-dizionario vuoto per quella missione
                        if mission_failed:
                            continue

                        # Si elimina dal dataframe del singolo sensore la colonna dei timestamp (questo crea automaticamente una copia del dataframe originale)
                        sensor_dataframe_copy = self.drop_columns(sensor_name, sensor_dataframe, data_config)

                        # Si estraggono i valori del dataframe in un array numpy
                        original_values = sensor_dataframe_copy.to_numpy(dtype=np.float32)

                        # Si modificano tali valori tenendo conto dei parametri definiti prima per la normalizzazione
                        sensor_mean = self.normalization_parameters_dict[sensor_name]['media']
                        sensor_std = self.normalization_parameters_dict[sensor_name]['deviazione standard']
                        normalized_values = (original_values - sensor_mean) / sensor_std

                        # Si genera ora il tensore pytorch
                        tensor = torch.tensor(normalized_values, dtype=torch.float32)

                        if sensor_name == 'Depth' or sensor_name == 'DepthVel':
                            continue

                        # Si salva il tensore nel dizionario in tutti gli altri casi
                        else:
                            self.pytorch_tensor_dict[trajectory][combination][sensor_name] = tensor

                    except Exception as e:
                        self.pytorch_tensor_dict[trajectory][combination] = {}
                        mission_failed = True
                        self.warn_count += 1
                        print(f"      [WARNING] Errore nella creazione del tensore associato al sensore {sensor_name} --> {e}")
                        continue

                print(f'      Tensore associato alla missione {trajectory} - {combination} è stato generato con {self.warn_count} nuovi warnings rilevati, con dimensioni: DVL = {self.pytorch_tensor_dict[trajectory][combination]['DVL'].shape}, IMU = {self.pytorch_tensor_dict[trajectory][combination]['IMU'].shape}, MOT = {self.pytorch_tensor_dict[trajectory][combination]['MOT'].shape}, GPS = {self.pytorch_tensor_dict[trajectory][combination]['GPS'].shape}.')

        return self


class PostProcessing:

    def __init__(self):

        # Dizionario per i Titoli (Coerente con i titoli dei capitoli/sezioni in blupolito)
        self.title_font = {
            'family': 'serif',      # Simula il font serif di Latin Modern usato all'interno del template Latex per la tesi
            'color': '#002E5F',     # Colore blupolito definito all'interno del template
            'weight': 'bold',       # Grassetto per far risaltare il titolo del grafico
            'size': 18,             # Dimensione equilibrata per il titolo del grafico
            'style': 'normal'
        }

        self.legend_font = {'family': 'serif',
                            'weight': 'bold',
                            'size': 16}
        self.tick_size = 16
        self.value_size = 14

        # Dizionario per le Etichette degli Assi (X e Y)
        self.axis_font = {
            'family': 'serif',      # Simula il font serif di Latin Modern usato all'interno del template Latex per la tesi
            'color': 'black',       # Testo nero ad alto contrasto per la massima leggibilità
            'weight': 'bold',     # Peso normale per le etichette descrittive
            'size': 16,             # Dimensione leggibile ma subordinata al titolo
            'style': 'normal'
        }

        self.waypoints_dict = {}            # Dizionario che conterrà le liste di waypoints in assi NED relativi di ogni traiettoria --> nella forma {'0': [], '1': []...}

        self.test_missions_dict = {}        # Dizionario che conterrà le liste dei range temporali associati alle singole traiettorie di ogni missione prescelta per il test --> nella forma {('0', '4'): [(), (), (), ()], ('0', '8'): [...], ...}

        self.warn_count = 0                 # Si inizializza il contatore dei warning per le operazioni iterative

        self.NN_recap_dict = {}             # Dizionario contenente i valori di recap delle prestazioni delle reti neurali

        self.first_mission = True           # Variabile booleana per l'intestazione del file di testo sull'errore RMSE --> se impostata a False si salta il blocco di intestazione con la versione della rete

        self.raw_values_dict = {}           # Dizionario che permette di immagazzinare i valori puri di ogni componente di errore (RMSE e Delta finale) per ogni missione e per ogni versione della rete --> nella forma {'v3.0.1': {('0', '1'): {('Percorso_1'): {'RMSE_E': val, 'RMSE_N': val, ... }, ('Percorso_2'): {}, ...}, 'v3.0.2': {}, ...}

        self.mean_values_dict = {}          # Dizionario che permette di immagazzinare i valori medi di ogni componente di errore (RMSE e Delta finale) per ogni missione e per ogni versione della rete --> nella forma {'v3.0.1': {('0', '1'): {'RMSE_E': val, 'RMSE_N': val, ... }}, 'v3.0.2': {}, ...}

        self.percentile_levels = (10, 90)  # Percentili (inferiore, superiore) calcolati insieme a media e mediana --> modificabili da qui (es. (5, 95))

        self.stats_values_dict = {}  # Dizionario che affianca mean_values_dict con mediana e percentili di ogni componente di errore --> nella forma {'v3.0.1': {('0', '1'): {'RMSE_E': {'mean': val, 'median': val, 'p10': val, 'p90': val}, ...}}, ...}

        self.metrics_dict = {"RMSE": {"RMSE_E": "RMSE East", "RMSE_N": "RMSE North", "RMSE_tot": "RMSE complessivo"},
                             "Delta": {"Delta_E": "Delta East finale", "Delta_N": "Delta North finale", "Delta_tot": "Delta tot finale"}}

        self.aggregate_keys = ('validation_missions', 'test_missions', 'total_missions')  # Chiavi delle missioni aggregate --> sono le sole per cui hanno senso ECDF, strip plot e bootstrap

        self.sort_versions = True  # Se True le versioni sono ordinate in modo numerico (v1.1.0, v1.1.1, ...) nei grafici di confronto, altrimenti si usa l'ordine di lettura dal file di testo

        # Colori associati alle versioni (slot della palette categorica) --> assegnati in ordine fisso, quindi una versione ha sempre lo stesso colore in tutti i grafici
        #self.version_colors = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
        self.version_colors = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647',   # 1-8: palette attuale (i grafici già generati non cambiano)
                               '#26c6ed', '#29818e', '#d02575', '#c261d1', '#7f8896', '#8c6d4f', '#acbe37', '#b4532a']   # 9-16: nuovi colori, scelti lontani dai primi 8 e tra loro

        #self.bootstrap_n = 10000  # Numero di ricampionamenti del bootstrap
        #self.bootstrap_ci = 95  # Livello di confidenza degli intervalli [%]
        #self.bootstrap_seed = 0  # Seed per la riproducibilità dei risultati

        self.bootstrap_values_dict = {}  # Dizionario con gli intervalli di confidenza calcolati --> nella forma {chiave missione: {metrica: {versione: {'Mediana': (stima, low, high), ...}}}}

    # ======================================================
    #            FUNZIONI DI STILE DEI GRAFICI
    # ======================================================

    # Funzione che rende in grassetto le etichette dei tick di un asse --> sugli assi logaritmici i valori sono scritti come numeri semplici (la notazione 10^x non supporta il grassetto)
    def _style_ticks(self, ax):

        for axis, scale, limits in ((ax.xaxis, ax.get_xscale(), ax.get_xlim()),
                                    (ax.yaxis, ax.get_yscale(), ax.get_ylim())):

            if scale == 'log':

                # La densità dei tick si sceglie in base all'ampiezza dell'intervallo rappresentato
                ratio = limits[1] / limits[0]
                if ratio > 300:
                    locator = LogLocator(base=10, subs=(1.0,))
                elif ratio > 30:
                    locator = LogLocator(base=10, subs=(1.0, 2.0, 5.0))
                elif ratio > 4:
                    locator = LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0, 7.0))
                else:
                    locator = MaxNLocator(nbins=7)

                axis.set_major_locator(locator)
                axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
                axis.set_minor_formatter(NullFormatter())

        # Si disegna la figura prima di modificare le etichette --> così i tick sono quelli definitivi
        ax.tick_params(axis='both', which='major', labelsize=self.tick_size)
        ax.figure.canvas.draw()
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight('bold')
            label.set_fontfamily('serif')

    # Funzione che posiziona la legenda su una riga all'interno della griglia, in alto --> il limite superiore dell'asse y viene alzato quanto basta perché la legenda non si sovrapponga ai dati
    #   data_top: valore massimo rappresentato  |  clearance: spazio [pt] da lasciare tra il massimo e la legenda (per l'eventuale valore scritto sopra di esso)
    def _legend_inside_top(self, fig, ax, handles, data_top, clearance):

        legend = ax.legend(handles=handles, loc='upper center', ncol=len(handles), prop=self.legend_font,
                           frameon=True,
                           framealpha=1.0, edgecolor='gray', handlelength=1.6, handletextpad=0.5, columnspacing=1.4)
        legend.set_zorder(10)

        # Si disegna la figura per conoscere le dimensioni effettive di asse e legenda
        fig.canvas.draw()
        legend_bottom = legend.get_window_extent().transformed(ax.transAxes.inverted()).y0
        axis_height = ax.get_window_extent().height * 72 / fig.dpi  # Altezza dell'asse in punti
        usable_fraction = legend_bottom - clearance / axis_height  # Frazione dell'asse (dal basso) disponibile per i dati

        # Il calcolo è svolto nello spazio trasformato dell'asse --> vale sia per scala lineare sia logaritmica
        transform = ax.yaxis.get_transform()
        low, high, top = transform.transform(np.array([*ax.get_ylim(), data_top], dtype=float))
        new_high = low + (top - low) / usable_fraction
        if new_high > high:
            ax.set_ylim(top=float(transform.inverted().transform(np.array([new_high]))[0]))

    # ======================================================
    #       DEFINIZIONE WAYPOINTS E TRAIETTORIE IDEALI
    # ======================================================

    # Funzione che permette la costruzione di un dizionario contenente le liste di waypoints (in coordinate WGS84 e UTM) di ogni traiettoria utilizzata
    def waypoints_dict_building(self, ROOT_DIR):

        # Si definisce la cartella di riferimento
        INPUT_FOLDER_PATH = os.path.join(ROOT_DIR, f'Telemetrie/Lista_punti')
        os.makedirs(INPUT_FOLDER_PATH, exist_ok=True)

        # Si definisce il percorso del file di output generato con il salvataggio
        OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, f"Dizionari_datasets")
        os.makedirs(OUTPUT_FOLDER_PATH, exist_ok=True)
        output_file_path = os.path.join(OUTPUT_FOLDER_PATH, "Waypoints_dict.pkl")

        print(f"\nInizio lettura waypoints dai file presenti in {INPUT_FOLDER_PATH}")

        for i, file in enumerate(sorted(os.listdir(INPUT_FOLDER_PATH))):

            # Si estrae il nome/numero della traiettoria a partire dal nome del file --> oltre alla sesta traiettoria il nome cambia e occorre usare due lettere
            if i <= 5:
                trajectory = file[-5:-4]
            else:
                trajectory = file[-6:-4]

            # Si inizializza la lista di punti associata alla traiettoria (se non presente)
            if trajectory not in self.waypoints_dict:
                self.waypoints_dict[trajectory] = {}

            if 'WGS84' not in self.waypoints_dict[trajectory]:
                self.waypoints_dict[trajectory]['WGS84'] = []

            if 'UTM' not in self.waypoints_dict[trajectory]:
                self.waypoints_dict[trajectory]['UTM'] = []

            if 'UTM_abs' not in self.waypoints_dict[trajectory]:
                self.waypoints_dict[trajectory]['UTM_abs'] = []

            input_file_path = os.path.join(INPUT_FOLDER_PATH, file)
            with open(input_file_path, "r+") as txt_points:

                # Si verifica che il file di testo non sia vuoto
                if os.stat(input_file_path).st_size == 0:
                    print(f"  [WARNING] Il file {file} è vuoto --> si procede senza considerarlo.")
                    continue

                # Si itera per ogni riga (trattata come stringa) presente all'interno del file di iterazione
                not_valid_lines = 0
                for idx, line in enumerate(txt_points):

                    try:

                        clean_line = line.rstrip()          # Si eliminano eventuali spazi e caratteri di spaziatura (\n o \r) a fine riga
                        values = clean_line.split(",")      # Si analizza la linea isolando i termini presenti (nome_punto, latitudine, longitudine)
                        latitude = float(values[1])         # Si isola il valore della latitudine trasformandolo in numero decimale
                        longitude = float(values[2])        # Si isola il valore della longitudine trasformandolo in numero decimale

                        # Si aggiorna il dizionario con le coordinate latitude/longitudine
                        tuple_WGS84_coord = (latitude, longitude)
                        self.waypoints_dict[trajectory]['WGS84'].append(tuple_WGS84_coord)

                        # Si gestiscono i vari casi --> se l'indice è 0 si ha il waiting_point, che viene salvato e utilizzato una volta definite le coordinate (0,0) al punto 1
                        if idx == 0:
                            East_coord, North_coord, _, _ = utm.from_latlon(float(latitude), float(longitude))
                            wait_point_coord = (East_coord, North_coord)
                        elif idx == 1:
                            East_coord_0, North_coord_0, _, _ = utm.from_latlon(latitude, longitude)
                            tuple_UTM_coord_0 = (wait_point_coord[0] - East_coord_0, wait_point_coord[1] - North_coord_0)
                            tuple_UTM_coord = (0, 0)
                            self.waypoints_dict[trajectory]['UTM'].append(tuple_UTM_coord_0)
                            self.waypoints_dict[trajectory]['UTM'].append(tuple_UTM_coord)
                        else:
                            East_coord, North_coord, _, _ = utm.from_latlon(float(latitude), float(longitude))
                            tuple_UTM_coord = (East_coord - East_coord_0, North_coord - North_coord_0)
                            self.waypoints_dict[trajectory]['UTM'].append(tuple_UTM_coord)

                        # Si aggiorna il dizionario con le coordinate UTM assolute
                        tuple_UTM_abs_coord = (East_coord, North_coord)
                        self.waypoints_dict[trajectory]['UTM_abs'].append(tuple_UTM_abs_coord)

                    except Exception as e:
                        not_valid_lines += 1
                        print(f"  [WARNING] Rilevato un errore generico nella lettura delle coordinate {idx} della traiettoria {trajectory}: {e}")
                        continue

            print(f"  Lettura waypoints per la traiettoria {trajectory} eseguita con {not_valid_lines} punti non validi.")

        # Salvataggio del dizionario dei waypoints in formato pickle
        try:

            with open(output_file_path, 'wb') as f:
                pickle.dump(self.waypoints_dict, f)

        except Exception as e:
            print(f"  [WARNING] Errore nel salvataggio del database dei waypoints in formato pickle --> {e}")

        return self

    # Funzione per la creazione dei grafici delle traiettorie ideali, partendo dal dizionario di waypoints generato
    def ideal_trajectories_plot_old(self, ROOT_DIR):

        print("\nDefinizione delle traiettorie ideali basate sui waypoints definiti:")

        # Si itera per ogni percorso contenuto all'interno del dizionario di punti
        points_dict = self.waypoints_dict.copy()
        warn_counts = 0
        for trajectory_name, trajectory_points_list in points_dict.items():

            try:

                # Si itera per ogni metodo di espressione delle coordinate contenuto all'interno del dizionario --> per estrarre una lista con le sole coordinate East e una con quelle North
                East_list = []
                North_list = []
                for coord_type, coord_list in trajectory_points_list.items():

                    # Si salvano i soli dati associati al metodo UTM in un nuovo dizionario
                    if coord_type == "UTM":

                        # Si itera su ogni punto contenuto all'interno della lista di tuple contenenti le coordinate
                        for (East, North) in coord_list:
                            East_list.append(East)
                            North_list.append(North)

                # noinspection PyTypeChecker
                plt.figure(figsize=(10, 6), constrained_layout=True)

                # Si richiama il plot dei punti utilizzando come input il dizionario tramite formulazione data
                plt.plot(East_list, North_list, label='Traiettoria ideale', linewidth=2.5, linestyle='--', marker='s', markersize=7)
                plt.xlabel("East [m]", fontdict=self.axis_font)
                plt.ylabel("North [m]", fontdict=self.axis_font)
                #plt.title(f"Traiettoria del {trajectory_name}", fontdict=self.title_font, loc='center', pad=10)
                plt.minorticks_on()
                plt.grid(visible=True, which='both', alpha=0.3)
                #plt.legend(loc="best")
                plt.axis('equal')

                OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN/Traiettorie_ideali')
                os.makedirs(OUTPUT_FOLDER_PATH, exist_ok=True)
                output_file_path = os.path.join(OUTPUT_FOLDER_PATH, f"Traiettoria_ideale_{trajectory_name}.pdf")
                plt.savefig(output_file_path, bbox_inches='tight')
                #plt.show()
                plt.close()

            except Exception as e:
                warn_counts += 1
                print(f"  [WARNING] Errore nella generazione dei grafici ideali per la traiettoria {trajectory_name}--> {e}")
                continue

        print(f"  Traiettorie generate e salvate con {warn_counts} warnings (ogni warning è una figura non salvata).")

    # Versione generata da Claude
    @staticmethod
    def _add_direction_arrows(path_x, path_y, East_list, North_list, color, min_len_frac=0.04, size=8, lw=2.0):
        """
        Aggiunge una piccola freccia a ">" a metà di ogni tratto tra waypoints consecutivi, orientata nel
        verso di percorrenza. Il punto medio è calcolato lungo la linea realmente disegnata (path_x, path_y),
        quindi sugli archi la freccia segue la curva. I tratti più corti di min_len_frac * estensione
        del grafico (es. waypoints quasi coincidenti) vengono saltati per non affollare la figura.
        """
        px, py = np.asarray(path_x, float), np.asarray(path_y, float)
        s = np.r_[0.0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]  # ascissa curvilinea lungo la linea
        span = max(np.ptp(px), np.ptp(py), 1e-9)
        tol = 1e-6 * span

        # Posizione di ogni waypoint lungo la linea: ricerca "in avanti", così i punti ripetuti
        # (es. origine a inizio e fine percorso) vengono associati all'occorrenza corretta
        idx, start = [], 0
        for e, n in zip(East_list, North_list):
            d = np.hypot(px[start:] - e, py[start:] - n)
            hit = np.flatnonzero(d < tol)
            start += int(hit[0]) if hit.size else int(np.argmin(d))
            idx.append(start)

        for a, b in zip(idx[:-1], idx[1:]):
            seg_len = s[b] - s[a]
            if seg_len < min_len_frac * span:
                continue
            s_mid = 0.5 * (s[a] + s[b])
            h = 0.05 * seg_len
            xm, ym = np.interp(s_mid, s, px), np.interp(s_mid, s, py)
            dx = np.interp(s_mid + h, s, px) - np.interp(s_mid - h, s, px)
            dy = np.interp(s_mid + h, s, py) - np.interp(s_mid - h, s, py)
            angle = np.degrees(np.arctan2(dy, dx))
            # Freccia ">" orientata lungo la tangente (il marker base punta verso l'alto, da cui il -90):
            # prima un alone bianco più spesso, poi il tratto colorato sopra
            arrow = MarkerStyle(CHEVRON, fillstyle='none', joinstyle='miter', capstyle='round').rotated(deg=angle - 90)
            plt.plot([xm], [ym], linestyle='none', marker=arrow, markersize=size,
                     markeredgecolor='white', markeredgewidth=lw + 2.4, zorder=3)
            plt.plot([xm], [ym], linestyle='none', marker=arrow, markersize=size,
                     markeredgecolor=color, markeredgewidth=lw, zorder=3.1)

    @staticmethod
    def _build_spiral_path(East_list, North_list, n_arc=60, min_turns=1.0, max_step_deg=120, tol=0.03):
        """
        Riconosce una spirale centrata sul primo (o sull'ultimo) waypoint e ne costruisce la curva.
        Condizioni: angolo sempre crescente o sempre decrescente, raggio non decrescente
        (tolleranza relativa tol), almeno min_turns giri completi.
        Il raggio è interpolato in funzione dell'angolo con PCHIP (monotono): i tratti a raggio costante
        restano archi di cerchio perfetti e la curva passa esattamente per i waypoint.
        Restituisce (path_x, path_y) oppure None se la traiettoria non è una spirale.
        """
        x = np.asarray(East_list, float)
        y = np.asarray(North_list, float)
        if len(x) < 5:
            return None

        # Il centro può essere il primo waypoint (spirale verso l'esterno) o l'ultimo (verso l'interno)
        for reverse in (False, True):
            xs, ys = (x[::-1], y[::-1]) if reverse else (x, y)
            cx, cy = xs[0], ys[0]
            dx, dy = xs[1:] - cx, ys[1:] - cy
            r = np.hypot(dx, dy)
            if r.min() <= 1e-9:
                continue
            if np.any(np.diff(r) < -tol * r[:-1]):          # il raggio non deve diminuire
                continue
            theta = np.unwrap(np.arctan2(dy, dx))
            dth = np.diff(theta)
            if not (np.all(dth > 0) or np.all(dth < 0)):    # verso di rotazione costante
                continue
            if np.abs(dth).max() > np.radians(max_step_deg):
                continue
            sign = 1.0 if dth[0] > 0 else -1.0
            phi = sign * (theta - theta[0])                 # angolo percorso, sempre crescente
            if phi[-1] < min_turns * 2 * np.pi:             # almeno un giro completo
                continue

            # Campionamento fitto dell'angolo tra waypoint consecutivi
            phi_d = np.concatenate([np.linspace(phi[i], phi[i + 1], n_arc, endpoint=False)
                                    for i in range(len(phi) - 1)] + [[phi[-1]]])
            try:
                from scipy.interpolate import PchipInterpolator
                r_d = PchipInterpolator(phi, r)(phi_d)
            except ImportError:                             # senza scipy: raggio interpolato linearmente
                r_d = np.interp(phi_d, phi, r)
            th_d = theta[0] + sign * phi_d

            # Il centro è un waypoint: il tratto centro -> primo punto resta rettilineo
            path_x = np.r_[cx, cx + r_d * np.cos(th_d)]
            path_y = np.r_[cy, cy + r_d * np.sin(th_d)]
            if reverse:
                path_x, path_y = path_x[::-1], path_y[::-1]
            return path_x, path_y
        return None

    @staticmethod
    def _fit_circle_trimmed(x, y, tol=0.05, min_pts=6, max_gap_deg=120, min_frac=0.6):
        """
        Verifica se i punti descrivono (almeno in parte) una circonferenza.
        Fit ai minimi quadrati (Kåsa) scartando iterativamente il punto con residuo maggiore.
        Restituisce (cx, cy, r, mask_inlier) se il cerchio è riconosciuto, altrimenti None.
        """
        x, y = np.asarray(x, float), np.asarray(y, float)
        idx = np.arange(len(x))
        # Almeno min_frac dei waypoints deve stare sul cerchio: evita che una spezzata con pochi punti
        # casualmente allineati su un cerchio venga disegnata come arco (rientranze sui tratti dritti)
        min_keep = max(min_pts, int(np.ceil(min_frac * len(x))))
        while len(idx) >= min_keep:
            A = np.c_[2 * x[idx], 2 * y[idx], np.ones(len(idx))]
            b = x[idx] ** 2 + y[idx] ** 2
            cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
            r = np.sqrt(c + cx ** 2 + cy ** 2)
            res = np.abs(np.hypot(x[idx] - cx, y[idx] - cy) - r)
            if res.max() <= tol * r:
                # I punti devono circondare il centro (esclude allineamenti e archi parziali)
                ang = np.sort(np.arctan2(y[idx] - cy, x[idx] - cx))
                gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
                if np.degrees(gaps.max()) > max_gap_deg:
                    return None
                mask = np.zeros(len(x), bool)
                mask[idx] = True
                return cx, cy, r, mask
            idx = np.delete(idx, res.argmax())  # scarta il punto più lontano dal cerchio
        return None

    @staticmethod
    def _build_circular_path(East_list, North_list, circle_fit, n_arc=60):
        """
        Costruisce la polilinea da disegnare: archi di cerchio tra waypoint consecutivi
        che appartengono al cerchio, segmenti rettilinei per tutti gli altri.
        Il raggio viene interpolato tra i due punti, quindi la curva passa per i waypoint originali.
        """
        cx, cy, r, mask = circle_fit
        path_x, path_y = [East_list[0]], [North_list[0]]
        s = np.linspace(0, 1, n_arc)[1:]

        for i in range(len(East_list) - 1):
            if mask[i] and mask[i + 1]:
                a0 = np.arctan2(North_list[i] - cy, East_list[i] - cx)
                a1 = np.arctan2(North_list[i + 1] - cy, East_list[i + 1] - cx)
                r0 = np.hypot(East_list[i] - cx, North_list[i] - cy)
                r1 = np.hypot(East_list[i + 1] - cx, North_list[i + 1] - cy)
                da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi  # percorso angolare più breve
                ang = a0 + da * s
                rad = r0 + (r1 - r0) * s
                path_x.extend(cx + rad * np.cos(ang))
                path_y.extend(cy + rad * np.sin(ang))
            else:
                path_x.append(East_list[i + 1])
                path_y.append(North_list[i + 1])

        return path_x, path_y

    def ideal_trajectories_plot(self, ROOT_DIR, show_arrows=True):

        print("\nDefinizione delle traiettorie ideali basate sui waypoints definiti:")

        # Si itera per ogni percorso contenuto all'interno del dizionario di punti
        points_dict = self.waypoints_dict.copy()
        warn_counts = 0
        for trajectory_name, trajectory_points_list in points_dict.items():

            try:

                # Si itera per ogni metodo di espressione delle coordinate contenuto all'interno del dizionario --> per estrarre una lista con le sole coordinate East e una con quelle North
                East_list = []
                North_list = []
                for coord_type, coord_list in trajectory_points_list.items():

                    # Si salvano i soli dati associati al metodo UTM in un nuovo dizionario
                    if coord_type == "UTM":

                        # Si itera su ogni punto contenuto all'interno della lista di tuple contenenti le coordinate
                        for (East, North) in coord_list:
                            East_list.append(East)
                            North_list.append(North)

                # noinspection PyTypeChecker
                plt.figure(figsize=(10, 6), constrained_layout=True)

                # Si verifica il tipo di traiettoria: prima spirale, poi cerchio (anche parziale), altrimenti spezzata
                curve_path = self._build_spiral_path(East_list, North_list)
                circle_fit = None if curve_path is not None else self._fit_circle_trimmed(East_list, North_list)
                is_curved = curve_path is not None or circle_fit is not None

                # Si richiama il plot dei punti: se la traiettoria è curva si disegnano i soli marker,
                # altrimenti la linea tratteggiata che unisce i waypoints come in precedenza
                line, = plt.plot(East_list, North_list, label='Traiettoria ideale', linewidth=2.5,
                                 linestyle='none' if is_curved else '--', marker='s', markersize=7,
                                 color='#6cb0e0', markerfacecolor='#1f77b4', markeredgecolor='#1f77b4')

                # Nei casi curvi la linea è disegnata a parte, passando per tutti i waypoints
                if circle_fit is not None:
                    curve_path = self._build_circular_path(East_list, North_list, circle_fit)
                if is_curved:
                    plt.plot(*curve_path, linewidth=2.5, linestyle='--', color=line.get_color(), zorder=line.get_zorder() - 0.1)

                # Frecce di direzione a metà di ogni tratto (sulla linea realmente disegnata)
                if show_arrows:
                    arrow_x, arrow_y = curve_path if is_curved else (East_list, North_list)
                    self._add_direction_arrows(arrow_x, arrow_y, East_list, North_list, color=line.get_color())

                plt.xlabel("East [m]", fontdict=self.axis_font)
                plt.ylabel("North [m]", fontdict=self.axis_font)
                # plt.title(f"Traiettoria del {trajectory_name}", fontdict=self.title_font, loc='center', pad=10)
                plt.minorticks_on()
                plt.grid(visible=True, which='both', alpha=0.3)
                # plt.legend(loc="best")
                plt.axis('equal')

                OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN/Traiettorie_ideali')
                os.makedirs(OUTPUT_FOLDER_PATH, exist_ok=True)
                output_file_path = os.path.join(OUTPUT_FOLDER_PATH, f"Traiettoria_ideale_{trajectory_name}.pdf")
                plt.savefig(output_file_path, bbox_inches='tight')
                # plt.show()
                plt.close()

            except Exception as e:
                warn_counts += 1
                print(
                    f"  [WARNING] Errore nella generazione dei grafici ideali per la traiettoria {trajectory_name}--> {e}")
                continue

        print(f"  Traiettorie generate e salvate con {warn_counts} warnings (ogni warning è una figura non salvata).")

    # Funzione per la scrittura di un file .txt contenente tutti i valori (originali e convertiti) dei punti delle varie traiettorie
    def write_on_file(self, ROOT_DIR):

        OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN/Traiettorie_ideali')
        os.makedirs(OUTPUT_FOLDER_PATH, exist_ok=True)
        output_file_path = os.path.join(OUTPUT_FOLDER_PATH, f"Punti_missione.txt")

        try:

            print(f"\nTrascrizione su file di testo della lista dei waypoints in corso:")

            with open(output_file_path, "w+") as output_file:

                output_file.write("=" * 100 + "\n")
                output_file.write(" " * 18 + "ELENCO COMPLETO DEI PUNTI ASSOCIATI ALLE TRAIETTORIE DI MISSIONE\n")
                output_file.write("=" * 100 + "\n\n\n")

                # Si itera su ogni elemento del dizionario
                points_dict = self.waypoints_dict.copy()
                for trajectory_name, trajectory_points_list in points_dict.items():

                    output_file.write("-" * 100 + "\n")
                    output_file.write(" " * 40 + f"PERCORSO: {trajectory_name}" + "\n\n")

                    coord_type_list = list(trajectory_points_list.keys())
                    output_file.write(" " * 10 + f"Coordinate in formato: {coord_type_list[0]}" + " " * 10 + "|" + " " * 10 + f"Coordinate in formato: {coord_type_list[1]}" + "\n")

                    # Si itera sul numero dei punti e si scrive una riga di testo per ognuno
                    num_points = len(trajectory_points_list[coord_type_list[0]])
                    for i in range(num_points):
                        output_file.write(" " * 10 + f"({trajectory_points_list[coord_type_list[0]][i][0]:.7f}, {trajectory_points_list[coord_type_list[0]][i][1]:.7f})" + " " * 13 + " " * 13 + f"({trajectory_points_list[coord_type_list[1]][i][0]:.7f}, {trajectory_points_list[coord_type_list[1]][i][1]:.7f})""\n")

                    output_file.write("-" * 100 + "\n\n")

                output_file.write("=" * 100 + "\n\n")

            print(f"  Processo di salvataggio concluso correttamente.")

            return self

        except FileNotFoundError:
            raise FileNotFoundError(f"  [ERROR] Errore, cartella {OUTPUT_FOLDER_PATH} o file {output_file_path} non trovato") from None

        except Exception as e:
            print(f"  [WARNING] Errore nel processo di scrittura della lista di waypoints sul file {output_file_path} --> {e}")
            return 1

    # ======================================================
    #            SCOMPOSIZIONE MISSIONI DI TEST
    # ======================================================

    # Funzione interna che permette di costruire un dizionario
    def single_path_definition(self, processed_dataset):

        trajectory_0_intervals = {('0', '4'): [(177, 414), (635, 980), (1262, 2366), (2630, 3402)],
                                 ('0', '8'): [(268, 611), (891, 1201), (1367, 1848), (2010, 2525)],
                                 ('0', '12'): [(199, 693), (832, 1176), (1465, 2440), (2659, 3469)],
                                 ('0', '16'): [(0, 697), (875, 1151), (1334, 1808), (1985, 2223)]}

        trajectory_T_intervals = {('T1', 'A'): [(99, 410)], ('T1', 'B'): [(72, 582)], ('T1', 'C'): [(108, 493)], ('T1', 'D'): [(97, 610)],
                                  ('T2', 'A'): [(131, 1449)], ('T2', 'B'): [(88, 1096)], ('T2', 'C'): [(96, 1364)], ('T2', 'D'): [(84, 1256)],
                                  ('T3', 'A'): [(98, 852)], ('T3', 'B'): [(52, 922)], ('T3', 'C'): [(132, 1389)], ('T3', 'D'): [(104, 963)],
                                  ('T4', 'A'): [(107, 598)], ('T4', 'B'): [(463, 1345)], ('T4', 'C'): [(409, 888)], ('T4', 'D'): [(298, 1010)]}

        for (trajectory, combination) in self.test_missions_dict:

            # Si verifica che la lista di waypoints per la traiettoria di iterazione non sia vuota --> altrimenti c'è stato un problema
            if not self.waypoints_dict[trajectory]['UTM']:
                print(f"  [ERROR] Per la traiettoria {trajectory} la lista di waypoints risulta vuota. Impossibile proseguire l'analisi per questa traiettoria.")
                continue

            # Se la missione è una di quelle di test (T...) l'analisi è inutile e se è una di quelle della traiettoria 0 si sono definiti gli intervalli autonomamente
            if trajectory == '0':
                self.test_missions_dict[(trajectory, combination)] = trajectory_0_intervals[(trajectory, combination)]
                continue
            elif trajectory in ['T1', 'T2', 'T3', 'T4']:
                self.test_missions_dict[(trajectory, combination)] = trajectory_T_intervals[(trajectory, combination)]
                continue

            # Si verifica che il DataFrame non sia vuoto --> altrimenti si salta la missione
            resampled_dataframe = processed_dataset[trajectory][combination]
            if resampled_dataframe.empty:
                continue

            # Si definisce il timestamp iniziale del DataFrame come riferimento
            t0 = resampled_dataframe["timestamp"].iloc[0]

            # Si itera su ogni riga di ogni DataFrame presente nella lista delle missioni prescelte èer il test --> occorre gestire separatamente le T1, T2, T3 e T4
            start_found = False
            end_found = False
            rep_counter = 0
            start_time = None
            end_time = None
            for idx, line in resampled_dataframe.dropna().iterrows():

                # Si estraggono i valori di profondità del drone
                depth = line['Depth [m]']

                # Si converte il timestamp in secondi trascorsi dal timestamp di riferimento e si definisce il minimo delta temporale tra due percorsi
                t_s = (line['timestamp'] - t0).total_seconds()
                minimum_delta_time = 200

                # Si impone una condizione per verificare che sia stata completata una riemersione dopo essere arrivati alla fine --> altrimenti scatterebbe subito la condizione di start traiettoria
                if rep_counter >= 1:
                    if t_s - end_time <= 150:
                        continue

                # Si verifica che il drone sia nell'intorno del punto di attesa (il punto 0 del waypoints_dict) --> deve essere in un raggio di 1.5 metri
                if depth > 0.5 and not start_found:
                    start_time = t_s
                    start_found = True

                # Si definisce l'istante per cui il drone ha superato la quota di 6 metri (se sono nelle prime due ripetizioni) o 16 metri (se sono nelle ultime due) --> il check sul minimo delta_time è per essere sicuri che sia già una risalita e non ancora la prima discesa
                if start_found and (t_s - start_time) >= minimum_delta_time:

                    if rep_counter < 2:
                        min_valid_depth = 6
                    else:
                        min_valid_depth = 16

                    if depth <= min_valid_depth and not end_found:
                        end_time = t_s
                        end_found = True

                # Si aggiorna il contatore di traiettorie complete trovate e si salva la tupla con gli estremi di tempo della singola traiettoria
                if start_found and end_found:
                    rep_counter += 1
                    self.test_missions_dict[(trajectory, combination)].append((start_time, end_time))
                    start_found = False
                    end_found = False
                else:
                    continue

        return self

    # Funzione utile a inizializzare le chiavi del dizionario delle missioni di test tramite la lettura di un file di testo di input
    def test_missions_definition(self, processed_dataset, ROOT_DIR):

        # Si inizializza il percorso del file di testo che contiene l'elenco delle missioni prescelte per il test
        INPUT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Telemetrie')
        os.makedirs(INPUT_FOLDER_PATH, exist_ok=True)
        input_file_path = os.path.join(INPUT_FOLDER_PATH, f"Missioni_test.txt")

        # Si inizializza il percorso del file pickle contenente il dizionario delle missioni di test
        OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Dizionari_datasets')
        os.makedirs(OUTPUT_FOLDER_PATH, exist_ok=True)
        output_file_path = os.path.join(OUTPUT_FOLDER_PATH, f"Test_missions_dict.pkl")

        print(f"\n    Definizione missioni di test e scomposizione in singole traiettorie in corso:")

        try:

            self.warn_count = 0
            with open(input_file_path, "r") as t:

                # Si analizza il file riga per riga estraendo le tuple traiettoria-combinazione
                for line in t:

                    try:

                        clean_line = line.lstrip().rstrip()
                        values = clean_line.split(", ")
                        trajectory = values[0]
                        combination = values[1]
                        mission = (trajectory, combination)

                        # Si inizializza la chiave all'interno del dizionario
                        if mission not in self.test_missions_dict:
                            self.test_missions_dict[(trajectory, combination)] = []

                    except Exception as e:
                        self.warn_count += 1
                        print(f"    [WARNING] Errore nella fase di lettura e salvataggio del contenuto del file --> {e}")
                        continue

        except FileNotFoundError:
            raise FileNotFoundError(f"    [ERROR] Errore nel processo di estrazione dati dei waypoints. Ricontrollare esistenza del file {input_file_path}") from None

        # Si richiama la funzione per scomporre la missione nelle quattro ripetizioni della traiettoria
        self.single_path_definition(processed_dataset)

        # Si effettua il salvataggio del dizionario sul file pickle opportuno
        try:

            with open(output_file_path, 'wb') as f:
                pickle.dump(self.test_missions_dict, f)

        except Exception as e:
            self.warn_count += 1
            print(f'      [WARNING] Errore nel salvataggio del dizionario contenente tutti i dataframe in formato pickle --> {e}')

        print(f"    Dizionario delle missioni di test generato con {self.warn_count} warnings. Il dizionario è stato salvato all'interno del file {output_file_path} ")

        return self

    # ======================================================
    #       CALCOLO PARAMETRI E GRAFICI RETE NEURALE
    # ======================================================

    # Funzione interna che riceve in input i valori di RMSE della traiettoria e li trascrive su un file di testo riassuntivo
    def write_NN_recap_on_txt(self, ROOT_DIR, mission, path_name):

        # Si definisce il percorso di output del file
        OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN')
        os.makedirs(OUTPUT_FOLDER_PATH, exist_ok=True)
        output_file_path = os.path.join(OUTPUT_FOLDER_PATH, f"NN_evaluations_info.txt")

        try:

            print(f"\n  Salvataggio parametri di valutazione calcolati sul file di testo {output_file_path} in corso:")

            with open(output_file_path, "a") as output_file:

                if self.first_mission:
                    output_file.write("\n\n" + "=" * 100 + "\n")
                    output_file.write(" " * 26 + "RIASSUNTO VALORI DI RMSE (TEST vx)\n")
                    output_file.write("=" * 100 + "\n\n")

                output_file.write("\n" + "-" * 100 + "\n")
                output_file.write(f"\nPARAMETRI DI PERFORMANCE PER {mission} - {path_name}:\n")

                output_file.write(f"\nValori di Root Mean Square Error:\n")
                output_file.write(f"  RMSE in direzione East: {self.NN_recap_dict['RMSE_E']} m\n")
                output_file.write(f"  RMSE in direzione North: {self.NN_recap_dict['RMSE_N']} m\n")
                output_file.write(f"  RMSE complessivo: {self.NN_recap_dict['RMSE_tot']} m\n")

                output_file.write(f"\nValori di spostamento rispetto all'ultimo punto della missione:\n")
                output_file.write(f"  Delta_East finale: {self.NN_recap_dict['Delta_E_end']} m\n")
                output_file.write(f"  Delta_North finale: {self.NN_recap_dict['Delta_N_end']} m\n")
                output_file.write(f"  Delta_tot finale: {self.NN_recap_dict['Delta_tot_end']} m\n")

            print(f"    Salvataggio avvenuto correttamente.")

        except FileNotFoundError:
            raise FileNotFoundError(f"    [ERROR] Errore, cartella {OUTPUT_FOLDER_PATH} o file {output_file_path} non trovato") from None

        except Exception as e:
            print(f"    [WARNING] Errore nel processo di salvataggio su file dei dati --> {e}")
            return 1

        return self

    # Funzione che riceve in input una lista di tensori (rappresentanti i valori di posizione GPS e predette) per ogni missione di test e produce in output i 3 valori di errore RMSE
    def NN_recap_estimation(self, GPS_coordinates, NN_coordinates, ROOT_DIR, mission, path_name):

        print(f"\nCalcolo parametri di valutazione NN per la missione {mission[0]} - {mission[1]} in corso:")

        print(f"\n  Calcolo RMSE su assi E, N e complessiva:")

        # Si trasformano le liste di tensori in array numpy --> in modo da poter effettuare operazioni matematiche vettoriali
        GPS_coordinates_array = torch.cat(GPS_coordinates, dim=0).cpu().numpy()
        NN_coordinates_array = torch.cat(NN_coordinates, dim=0).cpu().numpy()

        # Si calcola l'errore RMSE per gli assi East e North separatamente
        self.NN_recap_dict['RMSE_E'] = np.sqrt(mean_squared_error(GPS_coordinates_array[:, 0], NN_coordinates_array[:, 0]))
        self.NN_recap_dict['RMSE_N'] = np.sqrt(mean_squared_error(GPS_coordinates_array[:, 1], NN_coordinates_array[:, 1]))

        # Si calcola l'errore RMSE complessivo sulla posizione --> si usa approccio differente per avere anche il vettore degli errori nel tempo, in modo da poterlo valutare graficamente
        total_errors = np.linalg.norm(GPS_coordinates_array - NN_coordinates_array, axis=1)  # Si calcola la norma di un vettore --> necessario per ottenere l'errore sulla posizione assoluta
        self.NN_recap_dict['RMSE_tot'] = np.sqrt(np.mean(total_errors ** 2))

        print(f'    Calcolo e salvataggio RMSE eseguito correttamente.')

        print(f"\n  Calcolo spostamenti lungo gli assi E, N e complessivo in corrispondenza del punto finale:")

        # Si scompongono i vettori nelle rispettive componenti
        GPS_East = [p[0] for p in GPS_coordinates_array]
        GPS_North = [p[1] for p in GPS_coordinates_array]
        NN_East = [p[0] for p in NN_coordinates_array]
        NN_North = [p[1] for p in NN_coordinates_array]

        # Si stampa il testo legato all'errore assoluto sulla posizione
        self.NN_recap_dict['Delta_E_end'] = np.abs(GPS_East[-1] - NN_East[-1])
        self.NN_recap_dict['Delta_N_end'] = np.abs(GPS_North[-1] - NN_North[-1])
        self.NN_recap_dict['Delta_tot_end'] = np.hypot(self.NN_recap_dict['Delta_E_end'], self.NN_recap_dict['Delta_N_end'])

        print(f"    Calcolo e salvataggio Delta eseguito correttamente.")

        # Si richiama la funzione per trascrivere le informazioni calcolate su file di testo
        self.write_NN_recap_on_txt(ROOT_DIR, mission, path_name)

        return self

    # Funzione che genera un grafico dati in input i dati target e quelli prodotti dalla rete con cui confrontarli e i nomi delle rispettive variabili
    def real_trajectories_plot(self, GPS_coordinates_list, NN_coordinates_list, GPS_origin, mission, path_name, title, ROOT_DIR):

        # Si inizializza il percorso del file di output che verrà generato
        OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, f'Risultati_NN/Traiettorie_reali')
        os.makedirs(OUTPUT_FOLDER_PATH, exist_ok=True)
        output_file_path = os.path.join(OUTPUT_FOLDER_PATH, f'Confronto_traiettorie_M{mission}_{path_name}.pdf')

        # Si trasformano le liste di tensori in array numpy --> in modo da poter effettuare operazioni matematiche vettoriali
        GPS_coordinates_array = torch.cat(GPS_coordinates_list, dim=0).cpu().numpy()
        NN_coordinates_array = torch.cat(NN_coordinates_list, dim=0).cpu().numpy()

        # Si scompone il vettore nelle rispettive componenti
        GPS_East = [p[0] for p in GPS_coordinates_array]
        GPS_North = [p[1] for p in GPS_coordinates_array]

        NN_East = [p[0] for p in NN_coordinates_array]
        NN_North = [p[1] for p in NN_coordinates_array]

        # noinspection PyTypeChecker
        plt.figure(figsize=(10, 6))

        #plt.plot(waypoints_East, waypoints_North, label = 'Waypoints', marker = 's', markersize = 6)
        plt.plot(GPS_East, GPS_North, color='blue', label='Target (GPS)', linewidth=2, linestyle='--')
        plt.plot(NN_East, NN_North, color='red', label='NavNet Prediction', linewidth=1.5, linestyle='-')

        # 2. Punti di Inizio (Start)
        plt.scatter(GPS_East[0], GPS_North[0], color='blue', s=50, edgecolors='black', zorder=5)
        #plt.text(GPS_East[0], GPS_North[0], f' Start ({GPS_East[0]:.2f}, {GPS_North[0]:.2f})', color='blue', fontsize=9, fontweight='bold', va='bottom')
        plt.scatter(NN_East[0], NN_North[0], color='red', s=50, edgecolors='black', zorder=5)
        #plt.text(NN_East[0], NN_North[0], f' Start NavNet ({NN_East[0]:.2f}, {NN_North[0]:.2f})', color='red', fontsize=9, fontweight='bold', va='bottom')

        # 3. Punti di Fine (End)
        plt.scatter(GPS_East[-1], GPS_North[-1], color='blue', marker='X', s=80, edgecolors='black', zorder=5)
        #plt.text(GPS_East[-1], GPS_North[-1], f' End Target ({GPS_East[-1]:.2f}, {GPS_North[-1]:.2f})', color='blue', fontsize=9, fontweight='bold', va='top')
        plt.scatter(NN_East[-1], NN_North[-1], color='red', marker='X', s=80, edgecolors='black', zorder=5)
        #plt.text(NN_East[-1], NN_North[-1], f' End NavNet ({NN_East[-1]:.2f}, {NN_North[-1]:.2f})', color='red', fontsize=9, fontweight='bold', va='bottom')

        # Definizione parametri grafico
        #plt.title(title, fontdict = self.title_font, loc ="center", pad = 10)
        plt.xlabel('East [m]', fontdict = self.axis_font)
        plt.ylabel('North [m]', fontdict = self.axis_font)
        plt.legend(fontsize = 15)
        plt.minorticks_on()
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.axis('equal')

        plt.savefig(output_file_path, bbox_inches='tight')
        plt.close()

    # Funzione che genera un grafico dell'evoluzione dell'errore in ogni istante dati i valori di posizione del GPS e quelli prodotti dalla rete --> occorre prevedere un meccanismo che la attivi unicamente
    def error_evolution_plot_old(self, GPS_coordinates_list, NN_coordinates_list, mission, path_name, title, ROOT_DIR):

        # Si inizializza il percorso del file di output che verrà generato
        OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, f'Risultati_NN/Evoluzione_errore')
        os.makedirs(OUTPUT_FOLDER_PATH, exist_ok=True)
        output_file_path = os.path.join(OUTPUT_FOLDER_PATH, f'Evoluzione_errore_M{mission}_{path_name}.pdf')

        # Si trasformano le liste di tensori in array numpy --> in modo da poter effettuare operazioni matematiche vettoriali
        GPS_coordinates_array = torch.cat(GPS_coordinates_list, dim=0).cpu().numpy()
        NN_coordinates_array = torch.cat(NN_coordinates_list, dim=0).cpu().numpy()

        # Si calcola l'errore sui due assi e si fa la conversione in componenti assolute
        err = np.linalg.norm(GPS_coordinates_array - NN_coordinates_array, axis=1)
        time = np.arange(len(err))

        # noinspection PyTypeChecker
        plt.figure(figsize=(10, 6))

        #plt.plot(waypoints_East, waypoints_North, label = 'Waypoints', marker = 's', markersize = 6)
        plt.plot(time, err, color='blue', linewidth=2, linestyle='--')

        # Definizione parametri grafico
        plt.title(title, fontdict = self.title_font, loc ="center", pad = 10)
        plt.xlabel('Time [s]', fontdict = self.axis_font)
        plt.ylabel('Position Error [m]', fontdict = self.axis_font)
        plt.minorticks_on()
        plt.grid(True, linestyle=':', alpha=0.5)

        plt.savefig(output_file_path, bbox_inches='tight')
        plt.close()

    # Seconda versione della funzione error_evolution_plot --> linea continua dell'errore di posizione con un triangolino in corrispondenza di ogni istante di aggiornamento della rete
    # Di default la rete produce una stima ogni secondo (batch_size_test = 1, coincidente con il GPS a 1 Hz) --> update_period = 1 mette un triangolino su ogni campione
    #   update_period: si marca un campione ogni update_period (es. update_period = 5 --> un triangolino ogni 5 secondi)
    #   update_times: lista opzionale di istanti [s] (relativi all'inizio del percorso) in cui marcare gli aggiornamenti --> se fornita ha la precedenza su update_period
    #   dt: passo temporale [s] tra due campioni consecutivi (batch_size_test * 1 s)
    def error_evolution_plot(self, GPS_coordinates_list, NN_coordinates_list, mission, path_name, title, ROOT_DIR, update_period=1, update_times=None, dt=1.0):

        # Si inizializza il percorso del file di output che verrà generato --> nome diverso dalla prima versione per non sovrascrivere i file
        OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, f'Risultati_NN/Evoluzione_errore')
        os.makedirs(OUTPUT_FOLDER_PATH, exist_ok=True)
        output_file_path = os.path.join(OUTPUT_FOLDER_PATH,
                                        f'Evoluzione_errore_aggiornamenti_M{mission}_{path_name}.pdf')

        # Si trasformano le liste di tensori in array numpy --> in modo da poter effettuare operazioni matematiche vettoriali
        GPS_coordinates_array = torch.cat(GPS_coordinates_list, dim=0).cpu().numpy()
        NN_coordinates_array = torch.cat(NN_coordinates_list, dim=0).cpu().numpy()

        # Si calcola l'errore di posizione assoluto in ogni istante e il relativo vettore dei tempi [s]
        err = np.linalg.norm(GPS_coordinates_array - NN_coordinates_array, axis=1)
        if err.size == 0:
            print(
                f"  [WARNING] Nessun campione disponibile per {mission} - {path_name}: grafico di evoluzione dell'errore non generato.")
            return self
        time = np.arange(len(err)) * dt

        # Si individuano gli indici dei campioni corrispondenti agli istanti di aggiornamento
        if update_times is None:
            update_idx = np.arange(0, len(err), max(int(update_period), 1))
        else:
            update_idx = np.unique(
                np.clip(np.rint(np.asarray(update_times, dtype=float) / dt).astype(int), 0, len(err) - 1))

        fig, ax = plt.subplots(figsize=(10, 6))

        # Linea continua dell'errore + triangolini (marker pieni con bordo scuro) negli istanti di aggiornamento
        ax.plot(time, err, color='blue', linewidth=1.5, linestyle='-', label='Position error')
        ax.plot(time[update_idx], err[update_idx], linestyle='none', marker='^', markersize=6,
                markerfacecolor='blue',
                markeredgecolor='black', markeredgewidth=0.6, zorder=3, label='NavNet update')

        # Definizione parametri grafico
        ax.set_title(title, fontdict=self.title_font, loc="center", pad=10)
        ax.set_xlabel('Time [s]', fontdict=self.axis_font)
        ax.set_ylabel('Position Error [m]', fontdict=self.axis_font)
        ax.legend()
        ax.minorticks_on()
        ax.grid(True, linestyle=':', alpha=0.5)

        fig.savefig(output_file_path, bbox_inches='tight')
        plt.close(fig)

        return self

    # Funzione che permette di stampare il grafico relativo alla loss function durante il training
    def plot_loss_function(self, loss_train, loss_val, epoche, ROOT_DIR, titolo='Evoluzione della Loss function'):

        # Si crea un vettore con un numero di elementi equispaziati per le epoche di iterazione
        epoch_vector = list(range(epoche))

        # noinspection PyTypeChecker
        plt.figure(figsize=(10, 6))

        # Disegniamo la traiettoria reale
        plt.plot(epoch_vector, loss_train, color='blue', label='Training loss', linewidth=2)
        plt.plot(epoch_vector, loss_val, color = 'red', label='Validation loss', linewidth=2)

        # Abbellimento grafico
        plt.title(titolo, fontdict=self.title_font)
        plt.xlabel('Epoche di addestramento', fontdict=self.axis_font)
        plt.ylabel('Loss function', fontdict=self.axis_font)
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.6)

        OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN')
        if not os.path.exists(OUTPUT_FOLDER_PATH):
            os.makedirs(OUTPUT_FOLDER_PATH)
        output_file_path = os.path.join(OUTPUT_FOLDER_PATH, 'Loss_function.pdf')

        plt.savefig(output_file_path, bbox_inches='tight')
        plt.close()

    # ======================================================
    #   ANALISI DETTAGLIATA DELLE CONFIGURAZIONI POSSIBILI
    # ======================================================

    # Funzione interna per la creazione dei grafici a barre che permettono di confrontare le varie versioni della rete
    def bar_graph_plot(self, ROOT_DIR):

        # Si scelgono le metriche da rappresentare nei grafici (un grafico per ogni missione e per ogni metrica elencata) e la conversione delle chiavi delle metriche nel testo da stampare in grafico
        metrics_dict = {"RMSE": {"RMSE_E": "RMSE East", "RMSE_N": "RMSE North", "RMSE_tot": "RMSE complessivo"},
                        "Delta": {"Delta_E": "Delta East finale", "Delta_N": "Delta North finale", "Delta_tot": "Delta tot finale"}}

        # Si genera un nuovo dizionario avente come chiave le missioni (tuple per missioni di training, stringhe per missioni di test e valori complessivi) --> a ognuna si associa una lista di tuple (chiave iterazione, valore medio)
        values_dict = {}
        for iteration_key, version_dict in self.mean_values_dict.items():

            for mission_key, mission_dict in version_dict.items():

                if mission_key not in values_dict:
                    values_dict[mission_key] = {}

                for metric_key, mean_value in mission_dict.items():

                    if metric_key not in values_dict[mission_key]:
                        values_dict[mission_key][metric_key] = []
                    values_dict[mission_key][metric_key].append((iteration_key, mean_value))

        # Si itera su ogni metrica di cui si vuole ottenere un grafico --> ognuna ha la propria cartella separata --> in ogni cartella sono contenuti i grafici di ogni chiave missione
        for plot_key, metrics in metrics_dict.items():

            # Si crea una sottocartella per ogni metrica
            PLOT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN', 'Evaluation_metrics_analysis', plot_key)
            os.makedirs(PLOT_FOLDER_PATH, exist_ok=True)

            # Per ogni chiave di missione si definisce un grafico differente
            for mission_key, mission_dict in values_dict.items():

                # Si inizializza l'ambiente grafico associato --> ci sono 3 grafici per classe
                #fig, axis = plt.subplots(2, 2, figsize=(10, 4.5))

                # Si inizializza l'ambiente grafico --> si definiscono separatamente fig e griglia poiché ho un numero di assi dispari --> posso avere più controllo sull'impaginazione
                fig = plt.figure(figsize=(20, 12), layout='constrained')
                gs = fig.add_gridspec(2, 4)
                axis = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[1, 1:3])]

                # Si definisce il titolo del grafico complessivo --> occorre impostare un titolo specifico per le metriche riassuntive
                if mission_key == 'test_missions':
                    fig_name, fig_title = f"{plot_key}_test_missions.pdf", f"Valori medi {plot_key.upper()} sulle missioni di test"
                elif mission_key == 'training_missions':
                    fig_name, fig_title = f"{plot_key}_training_missions.pdf", f"Valori medi {plot_key.upper()} sulle missioni di training"
                elif mission_key == 'total_missions':
                    fig_name, fig_title = f"{plot_key}_total_missions.pdf", f"Valori medi {plot_key.upper()} su tutte le missioni"
                elif isinstance(mission_key, tuple):
                    fig_name, fig_title = f"{plot_key}_{mission_key[0]}_{mission_key[1]}.pdf", f"Valori medi {plot_key.upper()} sulla missione {mission_key[0]} - {mission_key[1]}"
                else:
                    fig_name, fig_title = f"{plot_key}_{mission_key}.pdf", f"Valori medi {plot_key.upper()} sulla missione {mission_key}"

                fig.suptitle(fig_title, **self.title_font)

                # Si modificano i parametri di ogni grafico (nome asse y, titolo grafico...)
                for ax, (metric, axis_title) in zip(axis, metrics.items()):

                    # Si estrae la lista di tuple (chiave versione, valore medio) della missione di iterazione per ogni metrica considerata
                    values_tuple = mission_dict[metric]
                    values = [v[1] for v in values_tuple]

                    # Si inizializza il grafico a barre --> ci sono tanti elementi quante versioni di rete e ogni tab ha il colore blu
                    bar_graph = ax.bar(range(len(values_tuple)), values, color='tab:blue')

                    # Si evidenzia in verde la versione migliore della rete
                    try:
                        bar_graph[int(np.nanargmin(values))].set_color("tab:green")
                    except ValueError:
                        raise ValueError(f"  [ERROR] Array dei valori medi associato alla missione {mission_key} e alla metrica {metric} risulta essere composto solo da NaN.") from None

                    # Si scrive il valore sopra ogni barra --> si centra orizzontalmente rispetto alla barra, e si posiziona vicino alla fine della barra
                    for i, (version, value) in enumerate(values_tuple):
                        ax.text(i, value, f"{value:.2f}", ha='center', va='bottom', fontsize= 9, rotation= 45)

                    # Si definiscono i parametri associati agli assi di ogni subplot
                    ax.set_xticks(range(len(values_tuple)))
                    ax.set_xticklabels([f"v{version}" for version, _ in values_tuple], rotation=45, fontdict=self.axis_font)
                    ax.set_ylabel(f"{metric} [m]", fontdict=self.axis_font)
                    ax.set_title(f"Mean value {axis_title}", fontdict=self.axis_font)
                    ax.grid(axis="y", alpha=0.3)

                # Si salva il grafico e si chiude la figura per liberare memoria
                fig.savefig(os.path.join(PLOT_FOLDER_PATH, fig_name), dpi=150)
                plt.close(fig)

        return self

    # Funzione interna per la creazione dei box plot, utili per confrontare la distribuzione dei valori di errore (e non solo il valore medio) tra le varie versioni della rete
    def box_plot_old_old(self, ROOT_DIR, metric_groups=("RMSE",)):

        highlight_best = False

        # Si scelgono le metriche da rappresentare --> stessa struttura usata per i grafici a barre (per aggiungere i Delta basta passare metric_groups=("RMSE", "Delta"))
        metrics_dict = {"RMSE": {"RMSE_E": "RMSE East", "RMSE_N": "RMSE North", "RMSE_tot": "RMSE complessivo"},
                        "Delta": {"Delta_E": "Delta East finale", "Delta_N": "Delta North finale",
                                  "Delta_tot": "Delta tot finale"}}

        # Si genera un nuovo dizionario avente come chiave le missioni --> a ognuna si associa, per ogni metrica, una lista di tuple (chiave iterazione, lista dei valori grezzi)
        values_dict = {}
        for iteration_key, version_dict in self.raw_values_dict.items():

            for mission_key, mission_dict in version_dict.items():

                if mission_key not in values_dict:
                    values_dict[mission_key] = {}

                for metric_key, raw_values in mission_dict.items():

                    if metric_key not in values_dict[mission_key]:
                        values_dict[mission_key][metric_key] = []
                    values_dict[mission_key][metric_key].append((iteration_key, raw_values))

        for plot_key in metric_groups:

            metrics = metrics_dict[plot_key]

            # Si crea una sottocartella per ogni metrica --> separata da quella dei grafici a barre per non sovrascrivere i file
            PLOT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN', 'Evaluation_metrics_analysis', 'Box_plot', plot_key)
            os.makedirs(PLOT_FOLDER_PATH, exist_ok=True)

            # Per ogni chiave di missione si definisce un grafico differente
            for mission_key, mission_dict in values_dict.items():

                # Si inizializza l'ambiente grafico con la stessa impaginazione dei grafici a barre
                fig = plt.figure(figsize=(20, 12), layout='constrained')
                gs = fig.add_gridspec(2, 4)
                axis = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[1, 1:3])]

                # Si definisce il titolo del grafico complessivo
                if mission_key == 'test_missions':
                    fig_name, fig_title = f"{plot_key}_boxplot_test_missions.pdf", f"Distribuzione {plot_key.upper()} sulle missioni di test"
                elif mission_key == 'training_missions':
                    fig_name, fig_title = f"{plot_key}_boxplot_training_missions.pdf", f"Distribuzione {plot_key.upper()} sulle missioni di training"
                elif mission_key == 'total_missions':
                    fig_name, fig_title = f"{plot_key}_boxplot_total_missions.pdf", f"Distribuzione {plot_key.upper()} su tutte le missioni"
                elif isinstance(mission_key, tuple):
                    fig_name, fig_title = f"{plot_key}_boxplot_{mission_key[0]}_{mission_key[1]}.pdf", f"Distribuzione {plot_key.upper()} sulla missione {mission_key[0]} - {mission_key[1]}"
                else:
                    fig_name, fig_title = f"{plot_key}_boxplot_{mission_key}.pdf", f"Distribuzione {plot_key.upper()} sulla missione {mission_key}"

                fig.suptitle(fig_title, **self.title_font)

                for ax, (metric, axis_title) in zip(axis, metrics.items()):

                    # Si estraggono le versioni con almeno un valore valido --> si scartano eventuali NaN/inf (es. versioni con training divergente)
                    versions, samples = [], []
                    for version, raw_values in mission_dict.get(metric, []):
                        valid_values = np.asarray(raw_values, dtype=float)
                        valid_values = valid_values[np.isfinite(valid_values)]
                        if valid_values.size > 0:
                            versions.append(version)
                            samples.append(valid_values)

                    if not samples:
                        print(f"  [WARNING] Nessun valore valido per la missione {mission_key} e la metrica {metric}: grafico non generato.")
                        ax.set_axis_off()
                        continue

                    # Per le singole missioni ci sono solo 4 valori per versione --> si mostrano i punti reali al posto degli outlier
                    few_samples = max(len(s) for s in samples) <= 10

                    # Si inizializza il box plot --> ogni scatola è una versione, con baffi a 1.5 IQR, mediana (linea nera) e media (rombo bianco)
                    box_plot = ax.boxplot(samples, positions=range(len(samples)), widths=0.6, patch_artist=True,
                                          showmeans=True, showfliers=not few_samples,
                                          medianprops=dict(color='black', linewidth=1.5),
                                          meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black', markersize=4),
                                          flierprops=dict(marker='o', markersize=3, alpha=0.5))

                    # Ogni scatola ha il colore blu --> si evidenzia in verde la versione con la mediana minore
                    for box in box_plot['boxes']:
                        box.set_facecolor('tab:blue')
                        box.set_edgecolor('black')

                    if highlight_best:
                        box_plot['boxes'][int(np.argmin([np.median(s) for s in samples]))].set_facecolor('tab:green')

                    # Se i campioni sono pochi si sovrappongono i singoli valori con una piccola dispersione orizzontale (seed fisso per riproducibilità)
                    if few_samples:
                        rng = np.random.default_rng(0)
                        for i, s in enumerate(samples):
                            ax.scatter(i + rng.uniform(-0.12, 0.12, size=len(s)), s, s=14, color='black', alpha=0.7,
                                       zorder=3)

                    # Si definiscono i parametri associati agli assi di ogni subplot
                    ax.set_xticks(range(len(versions)))
                    ax.set_xticklabels([f"v{version}" for version in versions], rotation=45, fontdict=self.axis_font)
                    ax.set_ylabel(f"{metric} [m]", fontdict=self.axis_font)
                    ax.set_title(f"Distribution {axis_title}", fontdict=self.axis_font)

                    log_grid = False
                    if log_grid:
                        ax.set_yscale('log')
                        ax.grid(axis='y', which='both', alpha=0.3)
                    else:
                        ax.grid(axis="y", alpha=0.3)

                # Si usa lo spazio libero in basso a destra della griglia per la legenda
                legend_ax = fig.add_subplot(gs[1, 3])
                legend_ax.set_axis_off()
                legend_ax.legend(handles=[Line2D([0], [0], color='black', linewidth=1.5, label='Mediana'),
                                          Line2D([0], [0], marker='D', color='w', markerfacecolor='white',
                                                 markeredgecolor='black', markersize=6, label='Media'),
                                          Line2D([0], [0], marker='s', color='w', markerfacecolor='tab:green',
                                                 markersize=9, label='Mediana minore')],
                                 loc='center', frameon=False)

                # Si salva il grafico e si chiude la figura per liberare memoria
                fig.savefig(os.path.join(PLOT_FOLDER_PATH, fig_name), dpi=150)
                plt.close(fig)

        return self

    def box_plot_old(self, ROOT_DIR, metric_groups=("RMSE",)):

        highlight_best = False

        # Dimensione (in pt) del font dei valori di mediana e media scritti sopra ogni grafico --> aumentarla per le presentazioni
        stats_fontsize = 14

        # Si scelgono le metriche da rappresentare --> stessa struttura usata per i grafici a barre (per aggiungere i Delta basta passare metric_groups=("RMSE", "Delta"))
        metrics_dict = {"RMSE": {"RMSE_E": "RMSE East", "RMSE_N": "RMSE North", "RMSE_tot": "RMSE complessivo"},
                        "Delta": {"Delta_E": "Delta East finale", "Delta_N": "Delta North finale",
                                  "Delta_tot": "Delta tot finale"}}

        # Colori degli outlier --> pallini pieni sul tono del blu (riempimento coerente con le scatole, bordo piu' scuro per renderli leggibili)
        outlier_face_color = 'tab:blue'
        outlier_edge_color = 'navy'

        # Si genera un nuovo dizionario avente come chiave le missioni --> a ognuna si associa, per ogni metrica, una lista di tuple (chiave iterazione, lista dei valori grezzi)
        values_dict = {}
        for iteration_key, version_dict in self.raw_values_dict.items():

            for mission_key, mission_dict in version_dict.items():

                if mission_key not in values_dict:
                    values_dict[mission_key] = {}

                for metric_key, raw_values in mission_dict.items():

                    if metric_key not in values_dict[mission_key]:
                        values_dict[mission_key][metric_key] = []
                    values_dict[mission_key][metric_key].append((iteration_key, raw_values))

        for plot_key in metric_groups:

            metrics = metrics_dict[plot_key]

            # Si crea una sottocartella per ogni metrica --> separata da quella dei grafici a barre per non sovrascrivere i file
            PLOT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN', 'Evaluation_metrics_analysis', 'Box_plot',
                                            plot_key)
            os.makedirs(PLOT_FOLDER_PATH, exist_ok=True)

            # Per ogni chiave di missione si definisce un grafico differente
            for mission_key, mission_dict in values_dict.items():

                # Si inizializza l'ambiente grafico con la stessa impaginazione dei grafici a barre
                fig = plt.figure(figsize=(20, 12), layout='constrained')
                gs = fig.add_gridspec(2, 4)
                axis = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[1, 1:3])]

                # Si definisce il titolo del grafico complessivo
                if mission_key == 'test_missions':
                    fig_name, fig_title = f"{plot_key}_boxplot_test_missions.pdf", f"Distribuzione {plot_key.upper()} sulle missioni di test"
                elif mission_key == 'training_missions':
                    fig_name, fig_title = f"{plot_key}_boxplot_training_missions.pdf", f"Distribuzione {plot_key.upper()} sulle missioni di training"
                elif mission_key == 'total_missions':
                    fig_name, fig_title = f"{plot_key}_boxplot_total_missions.pdf", f"Distribuzione {plot_key.upper()} su tutte le missioni"
                elif isinstance(mission_key, tuple):
                    fig_name, fig_title = f"{plot_key}_boxplot_{mission_key[0]}_{mission_key[1]}.pdf", f"Distribuzione {plot_key.upper()} sulla missione {mission_key[0]} - {mission_key[1]}"
                else:
                    fig_name, fig_title = f"{plot_key}_boxplot_{mission_key}.pdf", f"Distribuzione {plot_key.upper()} sulla missione {mission_key}"

                fig.suptitle(fig_title, **self.title_font)

                fliers_shown = False  # Diventa True se almeno un subplot mostra gli outlier --> serve a decidere se inserirli in legenda

                for ax, (metric, axis_title) in zip(axis, metrics.items()):

                    # Si estraggono le versioni con almeno un valore valido --> si scartano eventuali NaN/inf (es. versioni con training divergente)
                    versions, samples = [], []
                    for version, raw_values in mission_dict.get(metric, []):
                        valid_values = np.asarray(raw_values, dtype=float)
                        valid_values = valid_values[np.isfinite(valid_values)]
                        if valid_values.size > 0:
                            versions.append(version)
                            samples.append(valid_values)

                    if not samples:
                        print(
                            f"  [WARNING] Nessun valore valido per la missione {mission_key} e la metrica {metric}: grafico non generato.")
                        ax.set_axis_off()
                        continue

                    # Per le singole missioni ci sono solo 4 valori per versione --> si mostrano i punti reali al posto degli outlier
                    few_samples = max(len(s) for s in samples) <= 10
                    fliers_shown = fliers_shown or not few_samples

                    # Si inizializza il box plot --> ogni scatola e' una versione, con baffi a 1.5 IQR, mediana (linea nera) e media (rombo bianco)
                    # Gli outlier sono pallini pieni (riempimento blu, bordo blu scuro)
                    box_plot = ax.boxplot(samples, positions=range(len(samples)), widths=0.6, patch_artist=True,
                                          showmeans=True, showfliers=not few_samples,
                                          medianprops=dict(color='black', linewidth=1.5),
                                          meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black',
                                                         markersize=4),
                                          flierprops=dict(marker='o', markersize=4, markerfacecolor=outlier_face_color,
                                                          markeredgecolor=outlier_edge_color, markeredgewidth=0.5,
                                                          linestyle='none', alpha=0.8))

                    # Ogni scatola ha il colore blu --> si evidenzia in verde la versione con la mediana minore
                    for box in box_plot['boxes']:
                        box.set_facecolor('tab:blue')
                        box.set_edgecolor('black')

                    if highlight_best:
                        box_plot['boxes'][int(np.argmin([np.median(s) for s in samples]))].set_facecolor('tab:green')

                    # Se i campioni sono pochi si sovrappongono i singoli valori con una piccola dispersione orizzontale (seed fisso per riproducibilita')
                    if few_samples:
                        rng = np.random.default_rng(0)
                        for i, s in enumerate(samples):
                            ax.scatter(i + rng.uniform(-0.12, 0.12, size=len(s)), s, s=14, color='black', alpha=0.7,
                                       zorder=3)

                    # Si calcolano mediana e media di ogni versione (sugli stessi campioni usati dal box plot) e le si scrivono in due righe sopra il grafico,
                    # allineate in orizzontale alla scatola corrispondente --> fuori dall'area dei dati, quindi senza sovrapposizioni con baffi e outlier
                    medians = [np.median(s) for s in samples]
                    means = [np.mean(s) for s in samples]
                    stats_font = {**self.axis_font, 'size': stats_fontsize}

                    # Trasformazione mista: x in coordinate dati (posizione della scatola), y in coordinate relative all'asse (1 = bordo superiore del grafico)
                    # Le due righe sono distanziate dal bordo in punti (non in frazione dell'asse) --> restano ben separate anche cambiando stats_fontsize
                    x_data_y_axes = ax.get_xaxis_transform()
                    row_offset = {'Media': 1.0 * stats_fontsize, 'Mediana': 2.4 * stats_fontsize}

                    for i, (md, mu) in enumerate(zip(medians, means)):
                        ax.annotate(f"{md:.2f}", xy=(i, 1.0), xycoords=x_data_y_axes, xytext=(0, row_offset['Mediana']),
                                    textcoords='offset points', ha='center', va='center', annotation_clip=False,
                                    **{**stats_font, 'weight': 'bold'})
                        ax.annotate(f"{mu:.2f}", xy=(i, 1.0), xycoords=x_data_y_axes, xytext=(0, row_offset['Media']),
                                    textcoords='offset points', ha='center', va='center', annotation_clip=False,
                                    **stats_font)

                    # Intestazioni delle due righe, a sinistra del bordo del grafico
                    for label, offset in row_offset.items():
                        ax.annotate(label, xy=(0, 1.0), xycoords='axes fraction', xytext=(-8, offset),
                                    textcoords='offset points', ha='right', va='center', annotation_clip=False,
                                    **{**stats_font, 'weight': 'bold' if label == 'Mediana' else 'normal'})

                    # Si definiscono i parametri associati agli assi di ogni subplot --> etichette delle versioni ruotate a 45 gradi come nella versione originale
                    ax.set_xticks(range(len(versions)))
                    ax.set_xticklabels([f"v{version}" for version in versions], rotation=45, fontdict=self.axis_font)
                    ax.set_ylabel(f"{metric} [m]", fontdict=self.axis_font)
                    ax.set_title(f"Distribution {axis_title}", fontdict=self.axis_font, pad=3.4 * stats_fontsize)

                    log_grid = False
                    if log_grid:
                        ax.set_yscale('log')
                        ax.grid(axis='y', which='both', alpha=0.3)
                    else:
                        ax.grid(axis="y", alpha=0.3)

                # Si usa lo spazio libero in basso a destra della griglia per la legenda --> la voce "Mediana minore" compare solo se l'evidenziazione e' attiva
                legend_handles = [Line2D([0], [0], color='black', linewidth=1.5, label='Mediana'),
                                  Line2D([0], [0], marker='D', color='w', markerfacecolor='white',
                                         markeredgecolor='black', markersize=6, label='Media')]
                if fliers_shown:
                    legend_handles.append(Line2D([0], [0], marker='o', color='w', markerfacecolor=outlier_face_color,
                                                 markeredgecolor=outlier_edge_color, markersize=6, label='Outlier'))
                if highlight_best:
                    legend_handles.append(Line2D([0], [0], marker='s', color='w', markerfacecolor='tab:green',
                                                 markersize=9, label='Mediana minore'))

                legend_ax = fig.add_subplot(gs[1, 3])
                legend_ax.set_axis_off()
                legend_ax.legend(handles=legend_handles, loc='center', frameon=False)

                # Si salva il grafico e si chiude la figura per liberare memoria
                fig.savefig(os.path.join(PLOT_FOLDER_PATH, fig_name), dpi=150)
                plt.close(fig)

        return self


    @staticmethod
    def _distribution_stats1(values, percentile_levels=(10, 90)):

        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]

        # Se non ci sono valori validi si restituiscono tutti NaN --> le chiavi dei percentili sono nella forma 'p10', 'p90'
        if values.size == 0:
            return {'mean': np.nan, 'median': np.nan, **{f"p{int(p)}": np.nan for p in percentile_levels}}

        stats = {'mean': float(np.mean(values)), 'median': float(np.median(values))}
        for p, value in zip(percentile_levels, np.percentile(values, percentile_levels)):
            stats[f"p{int(p)}"] = float(value)

        return stats

    # Funzione interna che produce la riga di testo con mediana e percentili di una metrica (da scrivere sotto la riga della media in NN_mean_metrics_evaluation.txt)
    def _stats_line1(self, iteration_key, group_key, data_key, indent="        "):

        stats = self.stats_values_dict[iteration_key][group_key][data_key]
        p_low, p_high = self.percentile_levels

        return f"{indent}(mediana: {stats['median']}  |  P{int(p_low)}: {stats[f'p{int(p_low)}']}  |  P{int(p_high)}: {stats[f'p{int(p_high)}']})\n"

    def box_plot1(self, ROOT_DIR, metric_groups=("RMSE",)):

        highlight_best = False

        # Dimensione (in pt) del font dei valori di mediana e media scritti sopra ogni grafico --> aumentarla per le presentazioni
        stats_fontsize = 14

        # Si scelgono le metriche da rappresentare --> stessa struttura usata per i grafici a barre (per aggiungere i Delta basta passare metric_groups=("RMSE", "Delta"))
        metrics_dict = {"RMSE": {"RMSE_E": "RMSE East", "RMSE_N": "RMSE North", "RMSE_tot": "RMSE complessivo"},
                        "Delta": {"Delta_E": "Delta East finale", "Delta_N": "Delta North finale",
                                  "Delta_tot": "Delta tot finale"}}

        # Colori degli outlier --> pallini pieni sul tono del blu (riempimento coerente con le scatole, bordo piu' scuro per renderli leggibili)
        outlier_face_color = 'tab:blue'
        outlier_edge_color = 'navy'

        # Si genera un nuovo dizionario avente come chiave le missioni --> a ognuna si associa, per ogni metrica, una lista di tuple (chiave iterazione, lista dei valori grezzi)
        values_dict = {}
        for iteration_key, version_dict in self.raw_values_dict.items():

            for mission_key, mission_dict in version_dict.items():

                if mission_key not in values_dict:
                    values_dict[mission_key] = {}

                for metric_key, raw_values in mission_dict.items():

                    if metric_key not in values_dict[mission_key]:
                        values_dict[mission_key][metric_key] = []
                    values_dict[mission_key][metric_key].append((iteration_key, raw_values))

        for plot_key in metric_groups:

            metrics = metrics_dict[plot_key]

            # Si crea una sottocartella per ogni metrica --> separata da quella dei grafici a barre per non sovrascrivere i file
            PLOT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN', 'Evaluation_metrics_analysis', 'Box_plot',
                                            plot_key)
            os.makedirs(PLOT_FOLDER_PATH, exist_ok=True)

            # Per ogni chiave di missione si definisce un grafico differente
            for mission_key, mission_dict in values_dict.items():

                # Si inizializza l'ambiente grafico con la stessa impaginazione dei grafici a barre
                fig = plt.figure(figsize=(20, 12), layout='constrained')
                gs = fig.add_gridspec(2, 4)
                axis = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[1, 1:3])]

                # Si definisce il titolo del grafico complessivo
                if mission_key == 'test_missions':
                    fig_name, fig_title = f"{plot_key}_boxplot_test_missions.pdf", f"Distribuzione {plot_key.upper()} sulle missioni di test"
                elif mission_key == 'training_missions':
                    fig_name, fig_title = f"{plot_key}_boxplot_training_missions.pdf", f"Distribuzione {plot_key.upper()} sulle missioni di training"
                elif mission_key == 'total_missions':
                    fig_name, fig_title = f"{plot_key}_boxplot_total_missions.pdf", f"Distribuzione {plot_key.upper()} su tutte le missioni"
                elif isinstance(mission_key, tuple):
                    fig_name, fig_title = f"{plot_key}_boxplot_{mission_key[0]}_{mission_key[1]}.pdf", f"Distribuzione {plot_key.upper()} sulla missione {mission_key[0]} - {mission_key[1]}"
                else:
                    fig_name, fig_title = f"{plot_key}_boxplot_{mission_key}.pdf", f"Distribuzione {plot_key.upper()} sulla missione {mission_key}"

                fig.suptitle(fig_title, **self.title_font)

                fliers_shown = False  # Diventa True se almeno un subplot mostra gli outlier --> serve a decidere se inserirli in legenda

                for ax, (metric, axis_title) in zip(axis, metrics.items()):

                    # Si estraggono le versioni con almeno un valore valido --> si scartano eventuali NaN/inf (es. versioni con training divergente)
                    versions, samples = [], []
                    for version, raw_values in mission_dict.get(metric, []):
                        valid_values = np.asarray(raw_values, dtype=float)
                        valid_values = valid_values[np.isfinite(valid_values)]
                        if valid_values.size > 0:
                            versions.append(version)
                            samples.append(valid_values)

                    if not samples:
                        print(
                            f"  [WARNING] Nessun valore valido per la missione {mission_key} e la metrica {metric}: grafico non generato.")
                        ax.set_axis_off()
                        continue

                    # Per le singole missioni ci sono solo 4 valori per versione --> si mostrano i punti reali al posto degli outlier
                    few_samples = max(len(s) for s in samples) <= 10
                    fliers_shown = fliers_shown or not few_samples

                    # Si inizializza il box plot --> ogni scatola e' una versione, con baffi a 1.5 IQR, mediana (linea nera) e media (rombo bianco)
                    # Gli outlier sono pallini pieni (riempimento blu, bordo blu scuro)
                    box_plot = ax.boxplot(samples, positions=range(len(samples)), widths=0.6, patch_artist=True,
                                          showmeans=True, showfliers=not few_samples,
                                          medianprops=dict(color='black', linewidth=1.5),
                                          meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black',
                                                         markersize=4),
                                          flierprops=dict(marker='o', markersize=4, markerfacecolor=outlier_face_color,
                                                          markeredgecolor=outlier_edge_color, markeredgewidth=0.5,
                                                          linestyle='none', alpha=0.8))

                    # Ogni scatola ha il colore blu --> si evidenzia in verde la versione con la mediana minore
                    for box in box_plot['boxes']:
                        box.set_facecolor('tab:blue')
                        box.set_edgecolor('black')

                    if highlight_best:
                        box_plot['boxes'][int(np.argmin([np.median(s) for s in samples]))].set_facecolor('tab:green')

                    # Se i campioni sono pochi si sovrappongono i singoli valori con una piccola dispersione orizzontale (seed fisso per riproducibilita')
                    if few_samples:
                        rng = np.random.default_rng(0)
                        for i, s in enumerate(samples):
                            ax.scatter(i + rng.uniform(-0.12, 0.12, size=len(s)), s, s=14, color='black', alpha=0.7,
                                       zorder=3)

                    # Si calcolano media, mediana e percentili (10° e 90°) di ogni versione (sugli stessi campioni usati dal box plot) e li si scrivono in quattro righe sopra il grafico,
                    # allineate in orizzontale alla scatola corrispondente --> fuori dall'area dei dati, quindi senza sovrapposizioni con baffi e outlier
                    stats = [self._distribution_stats(s, self.percentile_levels) for s in samples]
                    stats_font = {**self.axis_font, 'size': stats_fontsize}

                    # Trasformazione mista: x in coordinate dati (posizione della scatola), y in coordinate relative all'asse (1 = bordo superiore del grafico)
                    # Le due righe sono distanziate dal bordo in punti (non in frazione dell'asse) --> restano ben separate anche cambiando stats_fontsize
                    x_data_y_axes = ax.get_xaxis_transform()
                    # Quattro righe (dal basso verso l'alto): percentile inferiore, media, mediana, percentile superiore --> (intestazione, chiave del dizionario delle statistiche, peso del font dei valori)
                    p_low, p_high = int(self.percentile_levels[0]), int(self.percentile_levels[1])
                    stats_rows = [(f"P{p_low}", f"p{p_low}", 'normal'), ('Media', 'mean', 'bold'),
                                  ('Mediana', 'median', 'bold'), (f"P{p_high}", f"p{p_high}", 'normal')]
                    row_offset = {label: (1.0 + 1.4 * k) * stats_fontsize for k, (label, _, _) in enumerate(stats_rows)}

                    for i, sample_stats in enumerate(stats):
                        for label, stat_key, weight in stats_rows:
                            ax.annotate(f"{sample_stats[stat_key]:.2f}", xy=(i, 1.0), xycoords=x_data_y_axes,
                                        xytext=(0, row_offset[label]),
                                        textcoords='offset points', ha='center', va='center', annotation_clip=False,
                                        **{**stats_font, 'weight': weight})

                    # Intestazioni delle righe, a sinistra del bordo del grafico
                    for label, offset in row_offset.items():
                        ax.annotate(label, xy=(0, 1.0), xycoords='axes fraction', xytext=(-8, offset),
                                    textcoords='offset points', ha='right', va='center', annotation_clip=False,
                                    **{**stats_font, 'weight': 'bold' if label == 'Mediana' else 'normal'})

                    # Si definiscono i parametri associati agli assi di ogni subplot --> etichette delle versioni ruotate a 45 gradi come nella versione originale
                    ax.set_xticks(range(len(versions)))
                    ax.set_xticklabels([f"v{version}" for version in versions], rotation=45, fontdict=self.axis_font)
                    ax.set_ylabel(f"{metric} [m]", fontdict=self.axis_font)
                    ax.set_title(f"Distribution {axis_title}", fontdict=self.axis_font,
                                 pad=(2.0 + 1.4 * (len(stats_rows) - 1)) * stats_fontsize)

                    log_grid = False
                    if log_grid:
                        ax.set_yscale('log')
                        ax.grid(axis='y', which='both', alpha=0.3)
                    else:
                        ax.grid(axis="y", alpha=0.3)

                # Si usa lo spazio libero in basso a destra della griglia per la legenda --> la voce "Mediana minore" compare solo se l'evidenziazione e' attiva
                legend_handles = [Line2D([0], [0], color='black', linewidth=1.5, label='Mediana'),
                                  Line2D([0], [0], marker='D', color='w', markerfacecolor='white',
                                         markeredgecolor='black', markersize=6, label='Media')]
                if fliers_shown:
                    legend_handles.append(Line2D([0], [0], marker='o', color='w', markerfacecolor=outlier_face_color, markeredgecolor=outlier_edge_color, markersize=6, label='Outlier'))
                if highlight_best:
                    legend_handles.append(Line2D([0], [0], marker='s', color='w', markerfacecolor='tab:green', markersize=9, label='Mediana minore'))

                legend_ax = fig.add_subplot(gs[1, 3])
                legend_ax.set_axis_off()
                legend_ax.legend(handles=legend_handles, loc='center', frameon=False)

                # Si salva il grafico e si chiude la figura per liberare memoria
                fig.savefig(os.path.join(PLOT_FOLDER_PATH, fig_name), dpi=150)
                plt.close(fig)

        return self

    # Funzione che permette di valutare per ogni missione la media dell'errore RMSE e in generale la media complessiva
    def eval_metrics_analysis1(self, ROOT_DIR):

        # Si definisce il percorso di input del file
        INPUT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN')
        os.makedirs(INPUT_FOLDER_PATH, exist_ok=True)
        input_file_path = os.path.join(INPUT_FOLDER_PATH, f"NN_evaluations_info.txt")

        # Si definisce il percorso di output del file
        OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN')
        os.makedirs(OUTPUT_FOLDER_PATH, exist_ok=True)
        output_file_path = os.path.join(OUTPUT_FOLDER_PATH, f"NN_mean_metrics_evaluation.txt")

        # Si inizializzano i parametri per la raccolta dati --> la chiave è la combinazione presente nel testo mentre la stringa associata diventa la chiave del dizionario successivo
        metrics = {"RMSE in direzione East": "RMSE_E",
                   "RMSE in direzione North": "RMSE_N",
                   "RMSE complessivo": "RMSE_tot",
                   "Delta_East finale": "Delta_E",
                   "Delta_North finale": "Delta_N",
                   "Delta_tot finale": "Delta_tot"}
        number = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"

        # -----------------------------------------------------
        #         ESTRAZIONE DATI DAL FILE DI TESTO
        # -----------------------------------------------------

        with open(input_file_path, 'r') as f:

            # Si impostano i pattern tipici per l'inizio di una differente versione e all'interno di questa per ogni traiettoria
            new_iter_pattern = re.compile(r"\s*RIASSUNTO\s+VALORI\s+DI\s+RMSE\s+\(TEST\s+v(\d+\.\d+\.\d+)\)", re.IGNORECASE)
            new_path_pattern = re.compile(r"\s*PARAMETRI\s+DI\s+PERFORMANCE\s+PER\s+\((.*?)\)\s+-\s+(Percorso_\d+):", re.IGNORECASE)
            data_pattern = re.compile(rf"^\s*({'|'.join(map(re.escape, metrics))}):\s*({number})\s*m\s*$", re.IGNORECASE)

            # Si legge riga per riga il file --> se si incontra un blocco di 3 righe in cui 2 iniziano con "=" si è all'inizio di una nuova iterazione --> ogni volta che si incontra un "-" si ha un nuovo percorso/traiettoria (ogni 4 percorsi)
            test_missions = ['T1', 'T2', 'T3', 'T4']
            iteration_key = None
            for line in f.readlines():

                # Si cerca il pattern di inizio missione --> si inizializza la chiave all'interno del dizionario
                new_iteration = new_iter_pattern.search(line)
                if new_iteration:
                    iteration_key = new_iteration.group(1)
                    if iteration_key not in self.raw_values_dict:
                        self.raw_values_dict[iteration_key] = {}
                    continue

                # Si cerca il pattern di inizio percorso --> si estraggono la tupla che indica la missione e il tag del percorso effettuato
                new_path = new_path_pattern.search(line)
                if new_path:

                    # Si salva la tupla associata alla missione per iterazioni future e si aggiorna il contatore del percorso
                    mission_id = tuple(re.findall(r"'([^']+)'", new_path.group(1)))

                    # Se sono nelle missioni di test voglio avere come indice solamente l'indice di traiettoria --> altrimenti nascerebbero 4 chiavi diverse per ognuno, avendo un solo percorso a simulazione
                    mission_key = mission_id[0] if mission_id[0] in test_missions else mission_id

                    # Si inizializza il dizionari che conterrà i dati estratti
                    if mission_key not in self.raw_values_dict[iteration_key]:
                        self.raw_values_dict[iteration_key][mission_key] = {}
                    if 'total_missions' not in self.raw_values_dict[iteration_key]:
                        self.raw_values_dict[iteration_key]['total_missions'] = {}
                    if 'training_missions' not in self.raw_values_dict[iteration_key]:
                        self.raw_values_dict[iteration_key]['training_missions'] = {}
                    if 'test_missions' not in self.raw_values_dict[iteration_key]:
                        self.raw_values_dict[iteration_key]['test_missions'] = {}

                # Se la linea coincide con un possibile pattern dei dati si entra nella condizione --> si salvano
                data = data_pattern.match(line)
                if data and iteration_key is not None:
                    data_key = metrics[data.group(1)]

                    # Si aggiunge il dato alla lista della missione opportuna
                    if data_key not in self.raw_values_dict[iteration_key][mission_key]:
                        self.raw_values_dict[iteration_key][mission_key][data_key] = []
                    self.raw_values_dict[iteration_key][mission_key][data_key].append(float(data.group(2)))

                    # Si aggiunge il dato alla lista unica contenente i dati di tutte le missioni --> utile per avere una panoramica completa
                    if data_key not in self.raw_values_dict[iteration_key]['total_missions']:
                        self.raw_values_dict[iteration_key]['total_missions'][data_key] = []
                    self.raw_values_dict[iteration_key]['total_missions'][data_key].append(float(data.group(2)))

                    # Si aggiunge alla lista contenente tutte le missioni a eccezione di quelle di test --> in modo da avere un indice sulle sole missioni di addestramento
                    if mission_key not in test_missions:
                        if data_key not in self.raw_values_dict[iteration_key]['training_missions']:
                            self.raw_values_dict[iteration_key]['training_missions'][data_key] = []
                        self.raw_values_dict[iteration_key]['training_missions'][data_key].append(float(data.group(2)))

                    # Si aggiunge alla lista contenente le sole missioni di test
                    if mission_key in test_missions:
                        if data_key not in self.raw_values_dict[iteration_key]['test_missions']:
                            self.raw_values_dict[iteration_key]['test_missions'][data_key] = []
                        self.raw_values_dict[iteration_key]['test_missions'][data_key].append(float(data.group(2)))


        # -----------------------------------------------------
        #         CALCOLO VALORI MEDI DEI PARAMETRI
        # -----------------------------------------------------

        for iteration_key, iteration_dict in self.raw_values_dict.items():

            if iteration_key not in self.mean_values_dict:
                self.mean_values_dict[iteration_key] = {}

            for mission_key, mission_dict in iteration_dict.items():

                if mission_key not in self.mean_values_dict[iteration_key]:
                    self.mean_values_dict[iteration_key][mission_key] = {}

                for data_key, data_list in mission_dict.items():

                    # Si effettua la media dei 4 valori presenti per ogni missione e per ogni metrica considerata
                    mean_value = np.mean(data_list)

                    # Si aggiorna il dizionario associato
                    self.mean_values_dict[iteration_key][mission_key][data_key] = mean_value


        # -----------------------------------------------------
        #         SCRITTURA PARAMETRI SUL FILE DI TESTO
        # -----------------------------------------------------

        with open(output_file_path, 'w', encoding='utf-8') as f:

            f.write("\n             VALUTAZIONE MEDIE METRICHE DI VALUTAZIONE\n\n")

            for iteration_key, iteration_dict in self.mean_values_dict.items():

                f.write(f"\n" + "-" * 80)
                f.write(f"\n  Parametri per iterazione {iteration_key}\n")
                f.write(f"-" * 80 + "\n")

                for mission_key, mission_dict in iteration_dict.items():

                    if mission_key == 'total_missions' or mission_key == 'training_missions' or mission_key == 'test_missions':
                        continue

                    f.write(f"\n    Missione: {mission_key}\n")

                    for data_key, mean_value in mission_dict.items():

                        f.write(f"      {data_key}: {mean_value}\n")

                # Prima di passare alla iterazione successiva si stampano i valori di media complessiva per ogni parametro
                f.write(f"\n    Medie complessive sul totalità delle missioni di addestramento:\n")
                for data_key, mean_value in self.mean_values_dict[iteration_key]['training_missions'].items():
                    f.write(f"      {data_key}: {mean_value}\n")

                f.write(f"\n    Medie complessive sulla totalità delle missioni di test:\n")
                for data_key, mean_value in self.mean_values_dict[iteration_key]['test_missions'].items():
                    f.write(f"      {data_key}: {mean_value}\n")

                f.write(f"\n    Medie complessive sulla totalità delle missioni:\n")
                for data_key, mean_value in self.mean_values_dict[iteration_key]['total_missions'].items():
                    f.write(f"      {data_key}: {mean_value}\n")


        # -----------------------------------------------------
        #           RAPPRESENTAZIONE GRAFICA MEDIE
        # -----------------------------------------------------

        # Si genera il grafico a barre
        self.bar_graph_plot(ROOT_DIR)

        # Si genera il box plot
        self.box_plot(ROOT_DIR)

        # Si genera il grafico a violino



        return self

    @staticmethod
    def _distribution_stats(values, percentile_levels=(10, 90)):

        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]

        # Se non ci sono valori validi si restituiscono tutti NaN --> le chiavi dei percentili sono nella forma 'p10', 'p90'
        if values.size == 0:
            return {'mean': np.nan, 'median': np.nan, **{f"p{int(p)}": np.nan for p in percentile_levels}}

        stats = {'mean': float(np.mean(values)), 'median': float(np.median(values))}
        for p, value in zip(percentile_levels, np.percentile(values, percentile_levels)):
            stats[f"p{int(p)}"] = float(value)

        return stats

    # Funzione interna che produce la riga di testo con mediana e percentili di una metrica (da scrivere sotto la riga della media in NN_mean_metrics_evaluation.txt)
    def _stats_line(self, iteration_key, group_key, data_key, indent="        "):

        stats = self.stats_values_dict[iteration_key][group_key][data_key]
        p_low, p_high = self.percentile_levels

        return f"{indent}(mediana: {stats['median']}  |  P{int(p_low)}: {stats[f'p{int(p_low)}']}  |  P{int(p_high)}: {stats[f'p{int(p_high)}']})\n"

    # ======================================================
    #      FUNZIONI DI SUPPORTO PER I GRAFICI DI CONFRONTO
    # ======================================================

    # Funzione che permette di ordinare le versioni in modo numerico (v1.1.2 prima di v1.1.10) --> le chiavi che non sono nel formato x.y.z vengono messe in fondo
    @staticmethod
    def _version_sort_key(version):

        try:
            return 0, tuple(int(part) for part in str(version).split('.'))
        except ValueError:
            return 1, (str(version),)

    # Funzione che riorganizza raw_values_dict --> si ottiene un dizionario nella forma {chiave_missione: {metrica: [(versione, lista valori), ...]}} con le versioni ordinate (se self.sort_versions è True)
    def _group_raw_values(self):

        values_dict = {}
        for iteration_key, version_dict in self.raw_values_dict.items():

            for mission_key, mission_dict in version_dict.items():

                for metric_key, raw_values in mission_dict.items():
                    values_dict.setdefault(mission_key, {}).setdefault(metric_key, []).append(
                        (iteration_key, raw_values))

        if self.sort_versions:
            for mission_dict in values_dict.values():
                for entries in mission_dict.values():
                    entries.sort(key=lambda entry: self._version_sort_key(entry[0]))

        return values_dict

    # Funzione che estrae da una lista di tuple (versione, valori) le sole versioni con almeno un valore valido --> si scartano eventuali NaN/inf (es. versioni con training divergente)
    @staticmethod
    def _clean_samples(entries):

        versions, samples = [], []
        for version, raw_values in entries:
            valid_values = np.asarray(raw_values, dtype=float)
            valid_values = valid_values[np.isfinite(valid_values)]
            if valid_values.size > 0:
                versions.append(version)
                samples.append(valid_values)

        return versions, samples

    # Funzione che associa a ogni versione un colore fisso (slot della palette categorica) --> il colore dipende solo dalla versione, quindi è lo stesso in ECDF, strip plot e bootstrap
    def _version_colors_map(self):

        versions = list(self.raw_values_dict.keys())
        if self.sort_versions:
            versions.sort(key=self._version_sort_key)

        if len(versions) > len(self.version_colors):
            print(
                f"  [WARNING] Ci sono {len(versions)} versioni ma solo {len(self.version_colors)} colori distinti: i colori verranno riutilizzati.")

        return {version: self.version_colors[i % len(self.version_colors)] for i, version in enumerate(versions)}

    # Funzione che restituisce (suffisso del nome file, descrizione per il titolo) in base alla chiave della missione --> stessa convenzione dei grafici a barre e dei box plot originali
    @staticmethod
    def _mission_labels(mission_key):

        if mission_key == 'test_missions':
            return 'test_missions', 'sulle missioni di test'
        elif mission_key == 'validation_missions':
            return 'validation_missions', 'sulle missioni di validazione'
        elif mission_key == 'total_missions':
            return 'total_missions', 'su tutte le missioni'
        elif isinstance(mission_key, tuple):
            return f"{mission_key[0]}_{mission_key[1]}", f"sulla missione {mission_key[0]} - {mission_key[1]}"
        else:
            return f"{mission_key}", f"sulla missione {mission_key}"

    # Funzione che verifica se tutti i campioni sono strettamente positivi --> necessario per usare la scala logaritmica
    @staticmethod
    def _all_positive(samples):

        return all(np.all(s > 0) for s in samples)

    # ======================================================
    #            BOX PLOT (UN GRAFICO PER METRICA)
    # ======================================================

    # Per ogni metrica (RMSE_E, RMSE_N, RMSE_tot) e per ogni chiave di missione si genera un grafico separato --> salvato nella sottocartella Box_plot/<metrica>
    # mission_keys permette di limitare i grafici a certe chiavi (es. self.aggregate_keys per i soli grafici aggregati) --> se None si realizzano per tutte le missioni, come in precedenza
    def box_plot(self, ROOT_DIR, metric_groups=("RMSE",), mission_keys=None):

        highlight_best = False

        # Colori degli outlier --> pallini pieni sul tono del blu (riempimento coerente con le scatole, bordo piu' scuro per renderli leggibili)
        outlier_face_color = 'tab:blue'
        outlier_edge_color = 'navy'

        # Dizionario avente come chiave le missioni --> a ognuna si associa, per ogni metrica, una lista di tuple (chiave iterazione, lista dei valori grezzi)
        values_dict = self._group_raw_values()

        for plot_key in metric_groups:

            metrics = self.metrics_dict[plot_key]

            # Si itera su ogni metrica --> ognuna ha la propria sottocartella (es. Box_plot/RMSE_E) in cui sono contenuti i grafici di ogni chiave missione
            for metric, axis_title in metrics.items():

                PLOT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN', 'Evaluation_metrics_analysis', 'Box_plot',
                                                metric)
                os.makedirs(PLOT_FOLDER_PATH, exist_ok=True)

                for mission_key, mission_dict in values_dict.items():

                    if mission_keys is not None and mission_key not in mission_keys:
                        continue

                    # Si definiscono nome del file e titolo del grafico
                    file_suffix, title_suffix = self._mission_labels(mission_key)
                    fig_name = f"{metric}_boxplot_{file_suffix}.pdf"
                    fig_title = f"Distribuzione {axis_title} {title_suffix}"

                    # Si estraggono le versioni con almeno un valore valido
                    versions, samples = self._clean_samples(mission_dict.get(metric, []))

                    if not samples:
                        print(
                            f"  [WARNING] Nessun valore valido per la missione {mission_key} e la metrica {metric}: grafico non generato.")
                        continue

                    # Per le singole missioni ci sono solo 4 valori per versione --> si mostrano i punti reali al posto degli outlier
                    few_samples = max(len(s) for s in samples) <= 10

                    fig, ax = plt.subplots(figsize=(10, 6.5), layout='constrained')

                    # Si inizializza il box plot --> ogni scatola e' una versione, con baffi a 1.5 IQR, mediana (linea nera) e media (rombo bianco)
                    # Gli outlier sono pallini pieni (riempimento blu, bordo blu scuro)
                    box_plot = ax.boxplot(samples, positions=range(len(samples)), widths=0.6, patch_artist=True,
                                          showmeans=True, showfliers=not few_samples,
                                          medianprops=dict(color='#f47230', linewidth=1.5),
                                          meanprops=dict(marker='D', markerfacecolor='white',
                                                         markeredgecolor='black',
                                                         markersize=4),
                                          flierprops=dict(marker='o', markersize=4,
                                                          markerfacecolor=outlier_face_color,
                                                          markeredgecolor=outlier_edge_color, markeredgewidth=0.5,
                                                          linestyle='none', alpha=0.8))

                    # Ogni scatola ha il colore blu --> si evidenzia in verde la versione con la mediana minore
                    for box in box_plot['boxes']:
                        box.set_facecolor('tab:blue')
                        box.set_edgecolor('black')

                    if highlight_best:
                        box_plot['boxes'][int(np.argmin([np.median(s) for s in samples]))].set_facecolor(
                            'tab:green')

                    # Se i campioni sono pochi si sovrappongono i singoli valori con una piccola dispersione orizzontale (seed fisso per riproducibilita')
                    if few_samples:
                        rng = np.random.default_rng(0)
                        for i, s in enumerate(samples):
                            ax.scatter(i + rng.uniform(-0.12, 0.12, size=len(s)), s, s=14, color='black', alpha=0.7,
                                       zorder=3)

                    # Si definiscono i parametri associati all'asse
                    ax.set_xticks(range(len(versions)))
                    ax.set_xticklabels([f"v{version}" for version in versions], rotation=45,
                                       fontdict=self.axis_font)
                    ax.set_ylabel(f"{metric} [m]", fontdict=self.axis_font)
                    #ax.set_title(fig_title, fontdict=self.title_font, pad=10)

                    log_grid = False
                    if log_grid:
                        ax.set_yscale('log')
                        ax.grid(axis='y', which='both', alpha=0.3)
                    else:
                        ax.grid(axis="y", alpha=0.3)

                    # Legenda in alto, dentro la griglia, su una riga --> la voce "Outlier" compare solo se gli outlier sono mostrati e "Mediana minore" solo se l'evidenziazione e' attiva
                    legend_handles = [Line2D([0], [0], color='#f47230', linewidth=1.5, label='Mediana'),
                                      Line2D([0], [0], marker='D', color='w', markerfacecolor='white',
                                             markeredgecolor='black', markersize=6, label='Media')]
                    if not few_samples:
                        legend_handles.append(
                            Line2D([0], [0], marker='o', color='w', markerfacecolor=outlier_face_color,
                                   markeredgecolor=outlier_edge_color, markersize=6, label='Outlier'))
                    if highlight_best:
                        legend_handles.append(Line2D([0], [0], marker='s', color='w', markerfacecolor='tab:green',
                                                     markersize=9, label='Mediana minore'))
                    # Il limite superiore dell'asse y viene alzato quanto basta perche' la legenda non si sovrapponga a outlier/punti (data_top = valore massimo rappresentato)
                    self._legend_inside_top(fig, ax, legend_handles, data_top=max(np.max(sample) for sample in samples),
                                            clearance=10)
                    self._style_ticks(ax)

                    # Si salva il grafico e si chiude la figura per liberare memoria
                    fig.savefig(os.path.join(PLOT_FOLDER_PATH, fig_name), dpi=150)
                    plt.close(fig)

        return self

    # ======================================================
    #                    ECDF (UNA CURVA PER VERSIONE)
    # ======================================================

    # Funzione che realizza la funzione di distribuzione cumulativa empirica (ECDF) dei valori di errore --> una curva per versione, si legge direttamente la frazione di missioni con errore minore di una soglia
    # Di default si realizzano i soli grafici aggregati (training, test, totale) --> per le singole missioni ci sono solo 4 valori e la curva non avrebbe significato
    # I grafici sono salvati in Evaluation_metrics_analysis/ECDF/<metrica>
    def ecdf_plot(self, ROOT_DIR, metric_groups=("RMSE",), mission_keys=None, log_x=True):

        values_dict = self._group_raw_values()
        version_colors = self._version_colors_map()
        line_styles = ['-', '--', '-.',
                       ':']  # Secondo canale di codifica oltre al colore --> le curve restano distinguibili anche per chi non distingue i colori o in stampa in bianco e nero

        if mission_keys is None:
            mission_keys = self.aggregate_keys

        for plot_key in metric_groups:

            for metric, axis_title in self.metrics_dict[plot_key].items():

                PLOT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN', 'Evaluation_metrics_analysis', 'ECDF',
                                                metric)
                os.makedirs(PLOT_FOLDER_PATH, exist_ok=True)

                for mission_key in mission_keys:

                    versions, samples = self._clean_samples(values_dict.get(mission_key, {}).get(metric, []))

                    if not samples:
                        print(
                            f"  [WARNING] Nessun valore valido per la missione {mission_key} e la metrica {metric}: ECDF non generata.")
                        continue

                    file_suffix, title_suffix = self._mission_labels(mission_key)
                    use_log = log_x and self._all_positive(samples)

                    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')

                    for i, (version, sample) in enumerate(zip(versions, samples)):
                        # Si ordinano i valori --> la frazione cumulata del k-esimo valore è k/n --> si aggiunge un punto iniziale a quota 0 per far partire la curva dal basso
                        x = np.sort(sample)
                        y = np.arange(1, len(x) + 1) / len(x)
                        ax.step(np.r_[x[0], x], np.r_[0.0, y], where='post', color=version_colors[version],
                                linewidth=2.0,
                                linestyle=line_styles[i % len(line_styles)], label=f"v{version}")

                    # Linee di riferimento sulla mediana (50%) e sul 90° percentile --> la loro intersezione con le curve permette di leggere direttamente i due valori
                    for quantile, text in ((0.5, 'Mediana'), (0.9, 'P90')):
                        ax.axhline(quantile, color='gray', linestyle=':', linewidth=1.0, alpha=0.8, zorder=1)
                        ax.text(0.01, quantile, text, transform=ax.get_yaxis_transform(), ha='left', va='bottom',
                                fontsize=self.value_size, fontweight='bold', color='black')

                    if use_log:
                        ax.set_xscale('log')
                    elif log_x:
                        print(
                            f"  [WARNING] Valori non positivi per {metric} ({mission_key}): ECDF realizzata con scala lineare.")

                    ax.set_ylim(0, 1.02)
                    ax.set_xlabel(f"{metric} [m]" + (" (scala logaritmica)" if use_log else ""),
                                  fontdict=self.axis_font)
                    ax.set_ylabel("Frazione di missioni con errore ≤ x", fontdict=self.axis_font)
                    ax.set_title(f"ECDF {axis_title} {title_suffix}", fontdict=self.title_font, pad=10)
                    ax.grid(True, which='both', linestyle=':', alpha=0.4)
                    ax.legend(loc='lower right', frameon=False, prop=self.legend_font)
                    self._style_ticks(ax)

                    fig.savefig(os.path.join(PLOT_FOLDER_PATH, f"{metric}_ecdf_{file_suffix}.pdf"), dpi=150)
                    plt.close(fig)

        return self

    # ======================================================
    #               STRIP PLOT (UN PUNTO PER MISSIONE)
    # ======================================================

    # Funzione che realizza uno strip plot: ogni missione è un punto (con piccola dispersione orizzontale), con mediana (linea nera) e media (rombo bianco) sovrapposte --> permette di vedere
    # quali e quante missioni sono responsabili degli outlier e quanti campioni sono effettivamente presenti per ogni versione (n riportato sotto l'etichetta)
    # Di default scala logaritmica --> altrimenti pochi valori molto grandi schiacciano tutti gli altri
    # I grafici sono salvati in Evaluation_metrics_analysis/Strip_plot/<metrica>
    def strip_plot(self, ROOT_DIR, metric_groups=("RMSE",), mission_keys=None, log_scale=True):

        values_dict = self._group_raw_values()
        version_colors = self._version_colors_map()

        if mission_keys is None:
            mission_keys = self.aggregate_keys

        for plot_key in metric_groups:

            for metric, axis_title in self.metrics_dict[plot_key].items():

                PLOT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN', 'Evaluation_metrics_analysis',
                                                'Strip_plot',
                                                metric)
                os.makedirs(PLOT_FOLDER_PATH, exist_ok=True)

                for mission_key in mission_keys:

                    versions, samples = self._clean_samples(values_dict.get(mission_key, {}).get(metric, []))

                    if not samples:
                        print(
                            f"  [WARNING] Nessun valore valido per la missione {mission_key} e la metrica {metric}: strip plot non generato.")
                        continue

                    file_suffix, title_suffix = self._mission_labels(mission_key)
                    use_log = log_scale and self._all_positive(samples)

                    fig, ax = plt.subplots(figsize=(max(10.0, 1.2 * len(versions)), 7.2), layout='constrained')

                    rng = np.random.default_rng(0)  # Seed fisso per riproducibilità della dispersione orizzontale
                    for i, (version, sample) in enumerate(zip(versions, samples)):
                        # Punti singoli (bordo bianco per distinguerli quando si sovrappongono), poi mediana e media sopra di essi
                        ax.scatter(i + rng.uniform(-0.18, 0.18, size=len(sample)), sample, s=36,
                                   color=version_colors[version],
                                   edgecolors='white', linewidths=0.6, alpha=0.9, zorder=3)
                        ax.hlines(np.median(sample), i - 0.32, i + 0.32, color='black', linewidth=2.0, zorder=4)
                        ax.scatter(i, np.mean(sample), marker='D', s=40, color='white', edgecolors='black',
                                   linewidths=1.0, zorder=5)

                    if use_log:
                        ax.set_yscale('log')
                    elif log_scale:
                        print(
                            f"  [WARNING] Valori non positivi per {metric} ({mission_key}): strip plot realizzato con scala lineare.")

                    ax.set_xlim(-0.6, len(samples) - 0.4)
                    ax.set_xticks(range(len(versions)))
                    ax.set_xticklabels([f"v{version}" for version in versions],
                                       fontdict=self.axis_font, rotation=45)
                    ax.set_ylabel(f"{metric} [m]" + (" (scala logaritmica)" if use_log else ""),
                                  fontdict=self.axis_font)
                    #ax.set_title(f"{axis_title} per singola missione {title_suffix}", fontdict=self.title_font, pad=10)
                    ax.grid(axis='y', which='major', alpha=0.3)
                    ax.grid(axis='y', which='minor', alpha=0.12)

                    legend_handles = [
                        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markeredgecolor='white',
                               markersize=7, label='Singola missione'),
                        Line2D([0], [0], color='black', linewidth=2.0, label='Mediana'),
                        Line2D([0], [0], marker='D', color='w', markerfacecolor='white', markeredgecolor='black',
                               markersize=6, label='Media')]
                    self._legend_inside_top(fig, ax, legend_handles,
                                            data_top=max(np.max(sample) for sample in samples),
                                            clearance=10)
                    self._style_ticks(ax)

                    fig.savefig(os.path.join(PLOT_FOLDER_PATH, f"{metric}_stripplot_{file_suffix}.pdf"), dpi=150)
                    plt.close(fig)

        return self

    # ======================================================
    #            BOOTSTRAP (INTERVALLI DI CONFIDENZA)
    # ======================================================

    # Funzione che stima gli intervalli di confidenza (metodo del percentile) di mediana, media e percentile superiore tramite bootstrap --> si ricampionano con reinserimento le missioni della versione
    # Restituisce un dizionario nella forma {'Mediana': (stima, limite inferiore, limite superiore), 'Media': (...), 'P90': (...)}
    def _bootstrap_ci(self, values, rng):

        values = np.asarray(values, dtype=float)
        p_high = int(self.percentile_levels[1])

        point_estimates = {'Mediana': np.median(values), 'Media': np.mean(values),
                           f"P{p_high}": np.percentile(values, p_high)}

        # Con una sola missione non ha senso parlare di intervallo di confidenza --> si restituiscono i soli valori puntuali
        if values.size < 2:
            return {name: (float(value), np.nan, np.nan) for name, value in point_estimates.items()}

        # Matrice [n_boot, n] di ricampionamenti --> ogni riga è un campione bootstrap della stessa dimensione dell'originale
        resampled = values[rng.integers(0, values.size, size=(self.bootstrap_n, values.size))]
        bootstrap_distributions = {'Mediana': np.median(resampled, axis=1), 'Media': np.mean(resampled, axis=1),
                                   f"P{p_high}": np.percentile(resampled, p_high, axis=1)}

        alpha = (100 - self.bootstrap_ci) / 2
        result = {}
        for name, distribution in bootstrap_distributions.items():
            low, high = np.percentile(distribution, [alpha, 100 - alpha])
            result[name] = (float(point_estimates[name]), float(low), float(high))

        return result

    # Funzione che calcola gli intervalli di confidenza bootstrap di ogni versione e li rappresenta (stima puntuale + intervallo) in tre pannelli: mediana, media e P90
    # Gli intervalli sono calcolati su ogni versione separatamente (non appaiati) --> se si sovrappongono molto non si può dire che una versione sia migliore dell'altra
    # I grafici sono salvati in Evaluation_metrics_analysis/Bootstrap/<metrica> e i valori numerici in Evaluation_metrics_analysis/Bootstrap/NN_bootstrap_CI.txt
    def bootstrap_plot(self, ROOT_DIR, metric_groups=("RMSE",), mission_keys=None):

        values_dict = self._group_raw_values()
        version_colors = self._version_colors_map()

        if mission_keys is None:
            mission_keys = self.aggregate_keys

        BOOTSTRAP_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN', 'Evaluation_metrics_analysis', 'Bootstrap')
        os.makedirs(BOOTSTRAP_FOLDER_PATH, exist_ok=True)

        self.bootstrap_values_dict = {}  # Nella forma {chiave missione: {metrica: {versione: {'Mediana': (stima, low, high), ...}}}}
        text_lines = []

        for plot_key in metric_groups:

            for metric, axis_title in self.metrics_dict[plot_key].items():

                PLOT_FOLDER_PATH = os.path.join(BOOTSTRAP_FOLDER_PATH, metric)
                os.makedirs(PLOT_FOLDER_PATH, exist_ok=True)

                for mission_key in mission_keys:

                    versions, samples = self._clean_samples(values_dict.get(mission_key, {}).get(metric, []))

                    if not samples:
                        print(
                            f"  [WARNING] Nessun valore valido per la missione {mission_key} e la metrica {metric}: bootstrap non eseguito.")
                        continue

                    file_suffix, title_suffix = self._mission_labels(mission_key)

                    # Si calcolano gli intervalli di ogni versione --> seed fisso per avere risultati riproducibili
                    rng = np.random.default_rng(self.bootstrap_seed)
                    results = {version: self._bootstrap_ci(sample, rng) for version, sample in
                               zip(versions, samples)}
                    self.bootstrap_values_dict.setdefault(mission_key, {}).setdefault(metric, {}).update(results)

                    stat_names = list(next(iter(results.values())).keys())

                    # Si trascrivono i valori sul file di testo
                    text_lines.append(f"\n  {axis_title} {title_suffix}\n")
                    for version, sample in zip(versions, samples):
                        text_lines.append(f"    v{version} (n={len(sample)}):  " + "  |  ".join(
                            f"{name}: {est:.2f} [{low:.2f}, {high:.2f}]" for name, (est, low, high) in
                            results[version].items()) + "\n")

                    # Un pannello per statistica --> scala verticale indipendente perché mediana, media e P90 hanno ordini di grandezza diversi
                    fig, axis = plt.subplots(1, len(stat_names), figsize=(4.6 * len(stat_names), 6),
                                             layout='constrained')
                    axis = np.atleast_1d(axis)
                    fig.suptitle(
                        f"Intervalli di confidenza bootstrap al {self.bootstrap_ci}% - {axis_title} {title_suffix}",
                        **self.title_font)

                    for ax, name in zip(axis, stat_names):

                        for i, version in enumerate(versions):

                            estimate, low, high = results[version][name]
                            color = version_colors[version]

                            if np.isfinite(low) and np.isfinite(high):
                                ax.errorbar(i, estimate, yerr=[[estimate - low], [high - estimate]], fmt='o',
                                            color=color, ecolor=color,
                                            elinewidth=2.2, capsize=6, capthick=2.2, markersize=9,
                                            markeredgecolor='white', markeredgewidth=1.0, zorder=3)
                            else:
                                ax.plot(i, estimate, 'o', color=color, markersize=9, markeredgecolor='white',
                                        markeredgewidth=1.0, zorder=3)

                            ax.annotate(f"{estimate:.2f}", xy=(i, estimate), xytext=(10, 0),
                                        textcoords='offset points',
                                        ha='left', va='center', fontsize=9, color='dimgray')

                        ax.set_xlim(-0.6, len(versions) - 0.4)
                        ax.set_xticks(range(len(versions)))
                        ax.set_xticklabels([f"v{version}" for version in versions], rotation=45,
                                           fontdict=self.axis_font)
                        ax.set_ylabel(f"{metric} [m]", fontdict=self.axis_font)
                        ax.set_title(name, fontdict=self.axis_font)
                        ax.grid(axis='y', alpha=0.3)

                    fig.savefig(os.path.join(PLOT_FOLDER_PATH, f"{metric}_bootstrap_{file_suffix}.pdf"), dpi=150)
                    plt.close(fig)

        # Si scrivono su file di testo i valori numerici degli intervalli (utili per tabelle in relazione)
        output_file_path = os.path.join(BOOTSTRAP_FOLDER_PATH, 'NN_bootstrap_CI.txt')
        with open(output_file_path, 'w', encoding='utf-8') as f:
            f.write("\n             INTERVALLI DI CONFIDENZA BOOTSTRAP\n\n")
            f.write(
                f"  Metodo del percentile, livello {self.bootstrap_ci}%, {self.bootstrap_n} ricampionamenti (seed {self.bootstrap_seed}).\n")
            f.write(
                "  Formato: stima [limite inferiore, limite superiore] --> gli intervalli sono calcolati separatamente per ogni versione (non appaiati).\n")
            f.write("".join(text_lines))

        return self

    # Funzione che rappresenta, per ogni versione, il campo di variazione dei valori registrati tra le singole missioni --> puramente descrittiva, non fa alcuna ipotesi sui dati
    #   - baffo sottile con due tacche: valore minimo e valore massimo registrati
    #   - barra spessa: intervallo tra i percentili inferiore e superiore (di default P10-P90)
    #   - linea nera: mediana  |  rombo bianco: media
    # La stessa funzione serve sia per l'RMSE (metric_groups=("RMSE",)) sia per l'errore di posizione al punto finale, cioè il Delta (metric_groups=("Delta",))
    # I grafici sono salvati in Evaluation_metrics_analysis/Range_plot/<metrica>
    def range_plot(self, ROOT_DIR, metric_groups=("RMSE",), mission_keys=None, log_scale=True):

        values_dict = self._group_raw_values()
        version_colors = self._version_colors_map()
        p_low, p_high = int(self.percentile_levels[0]), int(self.percentile_levels[1])

        if mission_keys is None:
            mission_keys = self.aggregate_keys

        for plot_key in metric_groups:

            for metric, axis_title in self.metrics_dict[plot_key].items():

                PLOT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN', 'Evaluation_metrics_analysis',
                                                'Range_plot', metric)
                os.makedirs(PLOT_FOLDER_PATH, exist_ok=True)

                for mission_key in mission_keys:

                    versions, samples = self._clean_samples(values_dict.get(mission_key, {}).get(metric, []))

                    if not samples:
                        print(
                            f"  [WARNING] Nessun valore valido per la missione {mission_key} e la metrica {metric}: range plot non generato.")
                        continue

                    file_suffix, title_suffix = self._mission_labels(mission_key)
                    use_log = log_scale and self._all_positive(samples)

                    fig, ax = plt.subplots(figsize=(max(10.0, 1.2 * len(versions)), 7.2), layout='constrained')

                    for i, (version, sample) in enumerate(zip(versions, samples)):
                        color = version_colors[version]
                        minimum, maximum = np.min(sample), np.max(sample)
                        low, high = np.percentile(sample, [p_low, p_high])
                        median, mean = np.median(sample), np.mean(sample)

                        # Baffo minimo-massimo con una tacca a ogni estremo
                        ax.vlines(i, minimum, maximum, color=color, linewidth=2.0, zorder=2)
                        ax.hlines([minimum, maximum], i - 0.12, i + 0.12, color=color, linewidth=2.0, zorder=2)

                        # Barra spessa tra i percentili e valori centrali (mediana e media) sopra di essa
                        ax.vlines(i, low, high, color=color, linewidth=14, zorder=3)
                        ax.hlines(median, i - 0.16, i + 0.16, color='black', linewidth=2.2, zorder=4)
                        ax.scatter(i, mean, marker='D', s=40, color='white', edgecolors='black', linewidths=1.0,
                                   zorder=5)

                        # Valori numerici di massimo, minimo (sopra e sotto le tacche) e mediana (a destra della barra)
                        ax.annotate(f"{maximum:.2f}", xy=(i, maximum), xytext=(0, 5), textcoords='offset points',
                                    ha='center', va='bottom', fontsize=self.value_size, fontweight='bold',
                                    color='black')
                        ax.annotate(f"{minimum:.2f}", xy=(i, minimum), xytext=(0, -5), textcoords='offset points',
                                    ha='center', va='top', fontsize=self.value_size, fontweight='bold',
                                    color='black')
                        ax.annotate(f"{median:.2f}", xy=(i + 0.16, median), xytext=(4, 0),
                                    textcoords='offset points', ha='left', va='center', fontsize=self.value_size,
                                    fontweight='bold', color='black')

                    if use_log:
                        ax.set_yscale('log')
                    elif log_scale:
                        print(
                            f"  [WARNING] Valori non positivi per {metric} ({mission_key}): range plot realizzato con scala lineare.")

                    ax.set_xlim(-0.6,
                                len(samples) - 0.3)  # Margine a destra per il valore della mediana dell'ultima versione
                    ax.margins(y=0.12)
                    ax.set_xticks(range(len(versions)))
                    ax.set_xticklabels(
                        [f"v{version}" for version in versions],
                        fontdict=self.axis_font, rotation=45)
                    ax.set_ylabel(f"{metric} [m]" + (" (scala logaritmica)" if use_log else ""),
                                  fontdict=self.axis_font)
                    #ax.set_title(f"Range di {axis_title} {title_suffix}", fontdict=self.title_font, pad=10)
                    ax.grid(axis='y', which='major', alpha=0.3)
                    ax.grid(axis='y', which='minor', alpha=0.12)

                    legend_handles = [Line2D([0], [0], color='gray', linewidth=2.0, label='Minimo - massimo'),
                                      Line2D([0], [0], color='gray', linewidth=9, label=f"P{p_low} - P{p_high}"),
                                      Line2D([0], [0], color='black', linewidth=2.2, label='Mediana'),
                                      Line2D([0], [0], marker='D', color='w', markerfacecolor='white',
                                             markeredgecolor='black', markersize=6, label='Media')]
                    # La distanza richiesta dalla legenda tiene conto del valore del massimo scritto sopra la tacca
                    self._legend_inside_top(fig, ax, legend_handles,
                                            data_top=max(np.max(sample) for sample in samples),
                                            clearance=self.value_size + 14)
                    self._style_ticks(ax)

                    fig.savefig(os.path.join(PLOT_FOLDER_PATH, f"{metric}_rangeplot_{file_suffix}.pdf"), dpi=150)
                    plt.close(fig)

        return self

    # Funzione che permette di valutare per ogni missione la media dell'errore RMSE e in generale la media complessiva
    def eval_metrics_analysis(self, ROOT_DIR):

        # Si definisce il percorso di input del file
        INPUT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN')
        os.makedirs(INPUT_FOLDER_PATH, exist_ok=True)
        input_file_path = os.path.join(INPUT_FOLDER_PATH, f"NN_evaluations_info.txt")

        # Si definisce il percorso di output del file
        OUTPUT_FOLDER_PATH = os.path.join(ROOT_DIR, 'Risultati_NN')
        os.makedirs(OUTPUT_FOLDER_PATH, exist_ok=True)
        output_file_path = os.path.join(OUTPUT_FOLDER_PATH, f"NN_mean_metrics_evaluation.txt")

        # Si inizializzano i parametri per la raccolta dati --> la chiave è la combinazione presente nel testo mentre la stringa associata diventa la chiave del dizionario successivo
        metrics = {"RMSE in direzione East": "RMSE_E",
                   "RMSE in direzione North": "RMSE_N",
                   "RMSE complessivo": "RMSE_tot",
                   "Delta_East finale": "Delta_E",
                   "Delta_North finale": "Delta_N",
                   "Delta_tot finale": "Delta_tot"}
        number = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"

        # -----------------------------------------------------
        #         ESTRAZIONE DATI DAL FILE DI TESTO
        # -----------------------------------------------------

        with open(input_file_path, 'r') as f:

            # Si impostano i pattern tipici per l'inizio di una differente versione e all'interno di questa per ogni traiettoria
            new_iter_pattern = re.compile(r"\s*RIASSUNTO\s+VALORI\s+DI\s+RMSE\s+\(TEST\s+v(\d+\.\d+\.\d+)\)",
                                          re.IGNORECASE)
            new_path_pattern = re.compile(
                r"\s*PARAMETRI\s+DI\s+PERFORMANCE\s+PER\s+\((.*?)\)\s+-\s+(Percorso_\d+):",
                re.IGNORECASE)
            data_pattern = re.compile(rf"^\s*({'|'.join(map(re.escape, metrics))}):\s*({number})\s*m\s*$",
                                      re.IGNORECASE)

            # Si legge riga per riga il file --> se si incontra un blocco di 3 righe in cui 2 iniziano con "=" si è all'inizio di una nuova iterazione --> ogni volta che si incontra un "-" si ha un nuovo percorso/traiettoria (ogni 4 percorsi)
            test_missions = ['T1', 'T2', 'T3', 'T4']
            iteration_key = None
            for line in f.readlines():

                # Si cerca il pattern di inizio missione --> si inizializza la chiave all'interno del dizionario
                new_iteration = new_iter_pattern.search(line)
                if new_iteration:
                    iteration_key = new_iteration.group(1)
                    if iteration_key not in self.raw_values_dict:
                        self.raw_values_dict[iteration_key] = {}
                    continue

                # Si cerca il pattern di inizio percorso --> si estraggono la tupla che indica la missione e il tag del percorso effettuato
                new_path = new_path_pattern.search(line)
                if new_path:

                    # Si salva la tupla associata alla missione per iterazioni future e si aggiorna il contatore del percorso
                    mission_id = tuple(re.findall(r"'([^']+)'", new_path.group(1)))

                    # Se sono nelle missioni di test voglio avere come indice solamente l'indice di traiettoria --> altrimenti nascerebbero 4 chiavi diverse per ognuno, avendo un solo percorso a simulazione
                    mission_key = mission_id[0] if mission_id[0] in test_missions else mission_id

                    # Si inizializza il dizionari che conterrà i dati estratti
                    if mission_key not in self.raw_values_dict[iteration_key]:
                        self.raw_values_dict[iteration_key][mission_key] = {}
                    if 'total_missions' not in self.raw_values_dict[iteration_key]:
                        self.raw_values_dict[iteration_key]['total_missions'] = {}
                    if 'validation_missions' not in self.raw_values_dict[iteration_key]:
                        self.raw_values_dict[iteration_key]['validation_missions'] = {}
                    if 'test_missions' not in self.raw_values_dict[iteration_key]:
                        self.raw_values_dict[iteration_key]['test_missions'] = {}

                # Se la linea coincide con un possibile pattern dei dati si entra nella condizione --> si salvano
                data = data_pattern.match(line)
                if data and iteration_key is not None:
                    data_key = metrics[data.group(1)]

                    # Si aggiunge il dato alla lista della missione opportuna
                    if data_key not in self.raw_values_dict[iteration_key][mission_key]:
                        self.raw_values_dict[iteration_key][mission_key][data_key] = []
                    self.raw_values_dict[iteration_key][mission_key][data_key].append(float(data.group(2)))

                    # Si aggiunge il dato alla lista unica contenente i dati di tutte le missioni --> utile per avere una panoramica completa
                    if data_key not in self.raw_values_dict[iteration_key]['total_missions']:
                        self.raw_values_dict[iteration_key]['total_missions'][data_key] = []
                    self.raw_values_dict[iteration_key]['total_missions'][data_key].append(float(data.group(2)))

                    # Si aggiunge alla lista contenente tutte le missioni a eccezione di quelle di test --> in modo da avere un indice sulle sole missioni di validazione
                    if mission_key not in test_missions:
                        if data_key not in self.raw_values_dict[iteration_key]['validation_missions']:
                            self.raw_values_dict[iteration_key]['validation_missions'][data_key] = []
                        self.raw_values_dict[iteration_key]['validation_missions'][data_key].append(
                            float(data.group(2)))

                    # Si aggiunge alla lista contenente le sole missioni di test
                    if mission_key in test_missions:
                        if data_key not in self.raw_values_dict[iteration_key]['test_missions']:
                            self.raw_values_dict[iteration_key]['test_missions'][data_key] = []
                        self.raw_values_dict[iteration_key]['test_missions'][data_key].append(float(data.group(2)))

        # -----------------------------------------------------
        #         CALCOLO VALORI MEDI DEI PARAMETRI
        # -----------------------------------------------------

        for iteration_key, iteration_dict in self.raw_values_dict.items():

            if iteration_key not in self.mean_values_dict:
                self.mean_values_dict[iteration_key] = {}

            for mission_key, mission_dict in iteration_dict.items():

                if mission_key not in self.mean_values_dict[iteration_key]:
                    self.mean_values_dict[iteration_key][mission_key] = {}

                for data_key, data_list in mission_dict.items():
                    # Si effettua la media dei 4 valori presenti per ogni missione e per ogni metrica considerata
                    mean_value = np.mean(data_list)

                    # Si aggiorna il dizionario associato
                    self.mean_values_dict[iteration_key][mission_key][data_key] = mean_value

        # -----------------------------------------------------
        #         SCRITTURA PARAMETRI SUL FILE DI TESTO
        # -----------------------------------------------------

        with open(output_file_path, 'w', encoding='utf-8') as f:

            f.write("\n             VALUTAZIONE MEDIE METRICHE DI VALUTAZIONE\n\n")

            for iteration_key, iteration_dict in self.mean_values_dict.items():

                f.write(f"\n" + "-" * 80)
                f.write(f"\n  Parametri per iterazione {iteration_key}\n")
                f.write(f"-" * 80 + "\n")

                for mission_key, mission_dict in iteration_dict.items():

                    if mission_key == 'total_missions' or mission_key == 'validation_missions' or mission_key == 'test_missions':
                        continue

                    f.write(f"\n    Missione: {mission_key}\n")

                    for data_key, mean_value in mission_dict.items():
                        f.write(f"      {data_key}: {mean_value}\n")

                # Prima di passare alla iterazione successiva si stampano i valori di media complessiva per ogni parametro
                f.write(f"\n    Medie complessive sul totalità delle missioni di validazione:\n")
                for data_key, mean_value in self.mean_values_dict[iteration_key]['validation_missions'].items():
                    f.write(f"      {data_key}: {mean_value}\n")

                f.write(f"\n    Medie complessive sulla totalità delle missioni di test:\n")
                for data_key, mean_value in self.mean_values_dict[iteration_key]['test_missions'].items():
                    f.write(f"      {data_key}: {mean_value}\n")

                f.write(f"\n    Medie complessive sulla totalità delle missioni:\n")
                for data_key, mean_value in self.mean_values_dict[iteration_key]['total_missions'].items():
                    f.write(f"      {data_key}: {mean_value}\n")

        # -----------------------------------------------------
        #           RAPPRESENTAZIONE GRAFICA MEDIE
        # -----------------------------------------------------

        # Si genera il grafico a barre
        self.bar_graph_plot(ROOT_DIR)

        # Si genera il box plot
        self.box_plot(ROOT_DIR)

        # Si generano le ECDF, gli strip plot e gli intervalli di confidenza bootstrap
        self.ecdf_plot(ROOT_DIR)
        self.strip_plot(ROOT_DIR)
        # self.bootstrap_plot(ROOT_DIR)

        # Si genera il range plot (minimo, P10-P90, massimo, mediana e media) per l'RMSE e per l'errore di posizione al punto finale (Delta)
        self.range_plot(ROOT_DIR, metric_groups=("RMSE", "Delta"))

        return self