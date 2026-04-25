#===============================
#Ερώτημα 4: Διαδραστική Οπτική Ανάλυση
#===============================
import pandas as pd
import numpy as np
import plotly.express as px

#===============================
# Load the dataset
#===============================
events_df = pd.read_csv('local_events_kozani_2025.csv')
mobility_df = pd.read_csv('urban_mobility_kozani_2025.csv')

#===============================
# Μετατροπή των ημερομηνιών σε datetime
#===============================
events_df['Date'] = pd.to_datetime(events_df['Date'])
mobility_df['Date'] = pd.to_datetime(mobility_df['Date'])

#===============================
# Ενοποίηση των δεδομένων με βάση την ημερομηνία
#===============================
merged_df = pd.merge(mobility_df, events_df, on='Date', how='left')

#Συμπλήρωση των κενών τιμών με κατάλληλες τιμές (π.χ., 0 για αριθμητικά δεδομένα, 'No Event' για κατηγορικά δεδομένα)
merged_df['EventType'] = merged_df['EventType'].fillna('No Event')
merged_df["Attendance"] = merged_df["Attendance"].fillna(0)
merged_df["BusPassengers"] = merged_df["BusPassengers"].fillna(0)
merged_df["BikeTrips"] = merged_df["BikeTrips"].fillna(0)
merged_df["ParkingOccupancy"] = merged_df["ParkingOccupancy"].fillna(0)

mean_traffic = merged_df["TrafficCount"].mean()
merged_df["TrafficCount"] = merged_df["TrafficCount"].fillna(mean_traffic)

#===============================
# Δημιουργία μεταβλητης IsHoliday
#===============================
merged_df['IsHoliday'] = merged_df['Date'].dt.dayofweek >= 5

# Δημιουργία πιο φιλικής κατήγορίας για dropdown
merged_df['DayType'] = np.where(merged_df['IsHoliday'], 'Holiday', 'Working Day')

#===============================
# Δημιουργία φιλτραρισμένων δεδομένων για την οπτικοποίηση
#===============================
all_df = merged_df.copy()
holiday_df = merged_df[merged_df['DayType'] == 'Holiday']
working_df = merged_df[merged_df['DayType'] == 'Working Day']
no_event_df = merged_df[merged_df['EventType'] == 'No Event']

#===============================
# Δημιουργία ξεχωριστων figures για κάθε φιλτρο
#===============================
fig_all = px.scatter(
    all_df, 
    x='Attendance', 
    y='ParkingOccupancy',
    color='EventType',
    hover_data=['Date', 'EventType', 'Attendance', 'ParkingOccupancy', 'TrafficCount', 'BusPassengers', 'BikeTrips', 'DayType'],
    title='All Data: Attendance vs Parking Occupancy', 
    labels={
        'Attendance': 'Expected / Recorded Attendance',
        'ParkingOccupancy': 'Parking Occupancy',
        'EventType': 'Type of Event'
    }
)

fig_holiday = px.scatter(
    holiday_df,
    x='Attendance',
    y='ParkingOccupancy',
    color='EventType',
    hover_data=['Date', 'EventType', 'Attendance', 'ParkingOccupancy', 'TrafficCount', 'BusPassengers', 'BikeTrips', 'DayType'],
    title='Holiday Data: Attendance vs Parking Occupancy',
    labels={
        'Attendance': 'Expected / Recorded Attendance',
        'ParkingOccupancy': 'Parking Occupancy',
        'EventType': 'Type of Event'
    }
)

fig_working = px.scatter(
    working_df,
    x='Attendance',
    y='ParkingOccupancy',
    color='EventType',
    hover_data=['Date', 'EventType', 'Attendance', 'ParkingOccupancy', 'TrafficCount', 'BusPassengers', 'BikeTrips', 'DayType'],
    title='Working Day Data: Attendance vs Parking Occupancy',
    labels={
        'Attendance': 'Expected / Recorded Attendance',
        'ParkingOccupancy': 'Parking Occupancy',
        'EventType': 'Type of Event'
    }
)

fig_no_event = px.scatter(
    no_event_df,
    x='Attendance',
    y='ParkingOccupancy',
    color='EventType',
    hover_data=['Date', 'EventType', 'Attendance', 'ParkingOccupancy', 'TrafficCount', 'BusPassengers', 'BikeTrips', 'DayType'],
    title='No Event Only: Attendance vs Parking Occupancy',
    labels={
        'Attendance': 'Expected / Recorded Attendance',
        'ParkingOccupancy': 'Parking Occupancy',
        'EventType': 'Type of Event'
    }
)

#===============================
# Χρήση του βασικου figure για να δημιουργήσουμε ένα dropdown menu
#===============================
fig = fig_all

#Αρχικα κρυβουμε όλα τα traces εκτός από το πρώτο (All Data)
for trace in fig_holiday.data:
    trace.visible = False
    fig.add_trace(trace)

for trace in fig_working.data:
    trace.visible = False
    fig.add_trace(trace)

for trace in fig_no_event.data:
    trace.visible = False
    fig.add_trace(trace)    

# Πλήθος των traces σε κάθε figure
n_all = len(fig_all.data)
n_holiday = len(fig_holiday.data)
n_working = len(fig_working.data)
n_no_event = len(fig_no_event.data)

# Λιστες ορατοτητας για κάθε επιλογή
visibility_all = [True] * n_all + [False] * n_holiday + [False] * n_working + [False] * n_no_event
visibility_holiday = [False] * n_all + [True] * n_holiday + [False] * n_working + [False] * n_no_event
visibility_working = [False] * n_all + [False] * n_holiday + [True] * n_working + [False] * n_no_event
visibility_no_event = [False] * n_all + [False] * n_holiday + [False] * n_working + [True] * n_no_event

#===============================
# Δημιουργία του dropdown menu
#===============================
fig.update_layout(
    updatemenus=[
        {
            'buttons': [
                {
                    'label': 'All Data', 
                    'method': 'update', 
                    'args': [
                        {'visible': visibility_all}, 
                        {'title': 'All Data: Attendance vs Parking Occupancy'}
                    ]
                },
                {
                    'label': 'Holiday', 
                    'method': 'update', 
                    'args': [
                        {'visible': visibility_holiday}, 
                        {'title': 'Holiday Data: Attendance vs Parking Occupancy'}
                    ]
                },
                {
                    'label': 'Working Days', 
                    'method': 'update', 
                    'args': [
                        {'visible': visibility_working}, 
                        {'title': 'Working Day Data: Attendance vs Parking Occupancy'}
                    ]
                },
                {
                    'label': 'No Event', 
                    'method': 'update', 
                    'args': [
                        {'visible': visibility_no_event}, 
                        {'title': 'No Event Only: Attendance vs Parking Occupancy'}
                    ]
                }
            ],
            'direction': 'down',
            'showactive': True,
            'x': 1.02,
            'xanchor': 'left',
            'y': 1,
            'yanchor': 'top'
        }
    ]

)

#===============================
# Εμφάνιση του διαδραστικού γραφήματος
# ===============================
fig.update_layout(
    template='plotly_white',
    width=1100,
    height=650
)

fig.show()

fig.write_html('interactive_visual_analysis.html')
print("Το διαδραστικό αρχείο αποθηκεύτηκε ως 'interactive_visual_analysis.html'.")