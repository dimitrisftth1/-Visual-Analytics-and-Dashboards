import pandas as pd #φορτωση βιβλιοθήκης pandas για ανάλυση δεδομένων
import numpy as np #φορτωση βιβλιοθήκης numpy για αριθμητικές λειτουργίες
#δημιουργία γραφήματος για την οπτικοποίηση των αποτελεσμάτων
import matplotlib.pyplot as plt #Ερωτημα 2: Ενοποίηση, καθαρισμός και διανυσματοποίηση δεδομένων
import seaborn as sns #Ερωτημα 3: EDA και σκεπτικο σχεδιασμού


#φορτωση δεδομένων από το αρχείο CSV
events_df = pd.read_csv('local_events_kozani_2025.csv')
mobility_df = pd.read_csv('urban_mobility_kozani_2025.csv')

#εμφάνιση των πρώτων γραμμών των δεδομένων για έλεγχο
print("Local Events Data:")
print(events_df.head())

print("\nUrban Mobility Data:")
print(mobility_df.head())

#μετατροπή της στήλης 'date' σε μορφή ημερομηνίας (datetime) για ευκολότερη ανάλυση
events_df['Date'] = pd.to_datetime(events_df['Date'])
mobility_df['Date'] = pd.to_datetime(mobility_df['Date'])

#εμφάνιση των τύπων δεδομένων για κάθε στήλη
print("\nτύποι δεδομένων local events:")
print(events_df.dtypes)

print("\nτύποι δεδομένων Urban Mobility Data:")
print(mobility_df.dtypes)

#===========================
# Ερώτημα 1: Data Analysis
#===========================

#συγχώνευση των δύο DataFrames με βάση την ημερομηνία για να αναλύσουμε τη σχέση μεταξύ εκδηλώσεων και κινητικότητας
merged_df = pd.merge(mobility_df, events_df,  on='Date', how='left')
merged_df['EventType'] = merged_df['EventType'].fillna('No Event')  # Αντικατάσταση των NaN με 'No Event' για τις ημερομηνίες χωρίς εκδηλώσεις

#εμφάνιση των πρώτων γραμμών του συγχωνευμένου πίνακα
print("\nMerged Data:")
print(merged_df.head())

#ανάλυση της σχέσης μεταξύ του αριθμού των εκδηλώσεων και της κινητικότητας
#συγκριση του αριθμού των εκδηλώσεων με τον αριθμό των μετακινήσεων
correlation = merged_df.groupby("EventType")[[
    "BusPassengers", 
    "BikeTrips",
    "ParkingOccupancy",
    "TrafficCount"
]].mean()

print("\nΕπιδράσεις των εκδηλώσεων στην κινητικότητα:")
print(correlation)

#ανάλυση της επιδρασης των αργιών στην κινητικότητα
if 'IsHoliday' not in merged_df.columns:
    # Δημιουργία στήλης IsHoliday με αρχική τιμή False
    merged_df['IsHoliday'] = merged_df['Date'].dt.dayofweek >= 5
else:
    merged_df['IsHoliday'] = merged_df['IsHoliday'].fillna(False)

# Σάββατο και Κυριακή θεωρούνται αργίες
holiday_correlation = merged_df.groupby('IsHoliday')[[
    "BusPassengers", 
    "BikeTrips",
    "ParkingOccupancy",
    "TrafficCount"
]].mean()

print("\nΕπιδράσεις των αργιών στην κινητικότητα:")
print(holiday_correlation)

#δημιουργία 2 γραφημάτων για τις επιδράσεις των εκδηλώσεων και των αργιών 
#(1 γραμμή, 2 στήλες)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

#γράφημα για τις επιδράσεις των εκδηλώσεων στην κινητικότητα
correlation['BusPassengers'].plot(kind='bar', title='Average Bus Passengers by Event Type', ax=ax1)
ax1.set_xlabel('Event Type')
ax1.set_ylabel('Average Bus Passengers')

#γράφημα για τις επιδράσεις των αργιών στην κινητικότητα
holiday_correlation['BusPassengers'].plot(kind='bar', title='Average Bus Passengers on Holidays vs Non-Holidays', ax=ax2)
ax2.set_xlabel('Is Holiday')
ax2.set_ylabel('Average Bus Passengers')

plt.tight_layout()
plt.show()

#============================
# Ερώτημα 2: Ενοποίηση, καθαρισμός και διανυσματοποίηση δεδομένων
#============================
print("\n" + "="*50)
print("Ερωτ2:Καθαρισμός, ενοποίηση και διανυσματοποίηση δεδομένων...")
print("="*50)

#---------------------------
# Έλεγχος για ελλείποντα δεδομένα
#---------------------------
print("\nΈλλειπεις τιμές:")
print(merged_df.isnull().sum())

#---------------------------
# Καθαρισμός δεδομένων: 
#---------------------------
merged_df["Attendance"] = merged_df["Attendance"].fillna(0)  # Αντικατάσταση ελλείποντων αριθμών παρακολούθησης με 0
merged_df["BusPassengers"] = merged_df["BusPassengers"].fillna(0)  # Αντικατάσταση ελλείποντων αριθμών επιβατών λεωφορείου με 0
merged_df["BikeTrips"] = merged_df["BikeTrips"].fillna(0)  # Αντικατάσταση ελλείποντων αριθμών ποδηλατικών διαδρομών με 0
merged_df["ParkingOccupancy"] = merged_df["ParkingOccupancy"].fillna(0)  # Αντικατάσταση ελλείποντων αριθμών πληρότητας πάρκινγκ με 0
# Υπολογισμός του μέσου όρου για την κυκλοφορία
mean_traffic = merged_df["TrafficCount"].mean()
merged_df["TrafficCount"] = merged_df["TrafficCount"].fillna(mean_traffic)  

print("\nΜετά τον καθαρισμό των δεδομένων:")
print(merged_df.isnull().sum())

#---------------------------
#Μετατροπή σε Numpy και Vectorization
#---------------------------
bus_arr = merged_df["BusPassengers"].to_numpy()
bike_arr = merged_df["BikeTrips"].to_numpy()
traffic_arr = merged_df["TrafficCount"].to_numpy()
attendance_arr = merged_df["Attendance"].to_numpy()


np_merged_data = merged_df[[
    "BusPassengers",
    "TrafficCount",
]].to_numpy()

print("\nΜετατροπή σε Numpy Array:")
print(np_merged_data[:5])  # Εμφάνιση των πρώτων 5 γραμμών του Numpy array

#---------------------------
#Υπολογισμός βαθμολογίας προτιμήσεων μεταφοράς
#----------------------------
merged_df["TransportPreferenceScore"] = np.where(
    (merged_df["BusPassengers"] + merged_df["BikeTrips"] + merged_df["TrafficCount"]) > 0,
    (merged_df["BusPassengers"] + merged_df["BikeTrips"]) / 
    (merged_df["BusPassengers"] + merged_df["BikeTrips"] + merged_df["TrafficCount"]),
    0
)


#---------------------------
#Υπολογισμός δεικτη συμφόρησης
#---------------------------
merged_df["EventCongestionIndex"] = merged_df["TrafficCount"] / (merged_df["Attendance"] + 1)  # Προσθήκη 1 για αποφυγή διαίρεσης με το μηδέν

#---------------------------
#Εμφάνιση των νεων δεικτών
#---------------------------
print("\nΝέοι δείκτες προτιμήσεων μεταφοράς και συμφόρησης:")
print(merged_df[[
    "Date", 
    "EventType", 
    "IsHoliday", 
    "TransportPreferenceScore",
    "EventCongestionIndex"
    ]].head())

#---------------------------
#Μέσοι όροι των νέων δεικτών ανά τύπο εκδήλωσης
#---------------------------
print("\nΜέσοι όροι των νέων δεικτών ανά τύπο εκδήλωσης:")
print(merged_df.groupby("EventType")[[
    "TransportPreferenceScore",
    "EventCongestionIndex"
]].mean())

#---------------------------
#Μέσοι όροι των νέων δεικτών ανά αργία
#---------------------------
print("\nΜέσοι όροι των νέων δεικτών ανά αργία:")
print(merged_df.groupby("IsHoliday")[[
    "TransportPreferenceScore",
    "EventCongestionIndex"
]].mean())


#============================
# Ερώτημα 3: EDA και σκεπτικο σχεδιασμού
#============================
print("\n" + "="*50)
print("Ερωτ3: EDA και σκεπτικο σχεδιασμού...")
print("="*50)

#Βελτιωση της αισθητικής των γραφημάτων με το seaborn
sns.set_style(style="whitegrid")

#-----------------------------
#Iστογράμματα για την κατανομή της κυκλοφορίας
#-----------------------------
plt.figure(figsize=(10, 6))
sns.histplot(data=merged_df, x="TrafficCount", bins=30, kde=True)
plt.title("Κατανομή όγκου της κυκλοφορίας")
plt.xlabel("Όγκος Κυκλοφορίας (TrafficCount)")
plt.ylabel("Συχνότητα")
plt.tight_layout()
plt.show()

#-----------------------------
#Γράφημα τασης για τις ποδηλατικές διαδρομές με την πάροδο του χρόνου
#-----------------------------
bike_trends = merged_df.groupby("Date")["BikeTrips"].mean().reset_index()

plt.figure(figsize=(10, 6))
sns.lineplot(data=bike_trends, x="Date", y="BikeTrips", marker="o")
plt.title("Τάση ποδηλατικών διαδρομών με την πάροδο του χρόνου")
plt.xlabel("Ημερομηνία")
plt.ylabel("Μέσος αριθμός ποδηλατικών διαδρομών")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#-----------------------------
#Ραβδογράμματα για τις μέσες τιμές των δεικτών ανά τύπο εκδήλωσης
#-----------------------------
traffic_by_event = merged_df.groupby("EventType")["TrafficCount"].mean().reset_index()
#Δημιουργία ραβδογράμματος για τον μέσο όρο της κυκλοφορίας ανά τύπο εκδήλωσης
plt.figure(figsize=(10, 6))
sns.barplot(data=traffic_by_event, x="EventType", y="TrafficCount")
plt.title("Μέσος όρος όγκου κυκλοφορίας ανά τύπο εκδήλωσης")
plt.xlabel("Τύπος Εκδήλωσης")
plt.ylabel("Μέσος Όγκος Κυκλοφορίας ")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()