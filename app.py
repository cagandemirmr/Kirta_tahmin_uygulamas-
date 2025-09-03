import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
import time

df=pd.read_csv("Muratpasa_dataset_2024 (1).csv")

# Feature Engineering
n_list = df.groupby('neighborhood').agg({'price': 'median'}).sort_values(by='price', ascending=False).index

n = df.groupby('neighborhood').agg({'price': 'median'}).reset_index()

df = df.merge(n, on='neighborhood', suffixes=('', '_n'))

df.rename(columns={'price_n': 'n'}, inplace=True)

a_list = df.groupby('building_age').agg({'price': 'median'}).sort_values(by='price').index

a = df.groupby('building_age').agg({'price': 'median'}).reset_index()

df = df.merge(a, on='building_age', suffixes=('', '_a'))

df.rename(columns={'price_a': 'a'}, inplace=True)

p = df.groupby('parking').agg({'price': 'median'}).reset_index()
df = df.merge(p, on='parking', suffixes=('', '_p'))
df.rename(columns={'price_p': 'p'}, inplace=True)

df.loc[df['neighborhood'].isin(n_list[:5]), 'neighborhood_d'] = 10
df.loc[df['neighborhood'].isin(n_list[5:10]), 'neighborhood_d'] = 9
df.loc[df['neighborhood'].isin(n_list[10:15]), 'neighborhood_d'] = 8
df.loc[df['neighborhood'].isin(n_list[15:20]), 'neighborhood_d'] = 7
df.loc[df['neighborhood'].isin(n_list[20:25]), 'neighborhood_d'] = 6
df.loc[df['neighborhood'].isin(n_list[25:30]), 'neighborhood_d'] = 5
df.loc[df['neighborhood'].isin(n_list[30:35]), 'neighborhood_d'] = 4
df.loc[df['neighborhood'].isin(n_list[35:40]), 'neighborhood_d'] = 3
df.loc[df['neighborhood'].isin(n_list[40:45]), 'neighborhood_d'] = 2
df.loc[df['neighborhood'].isin(n_list[45:]), 'neighborhood_d'] = 1


df.loc[(df['story'] != '1') & ((df['story'].astype(str)) == (df['story_building'].astype(int).astype(str))), 'story'] = 'Top floor'  # In Turkey,Top floors of buildings never preffered


s_list = df.groupby('story').agg({'price': 'median'}).sort_values(by='price').index
df.loc[df['story'].isin(s_list[:3]), 'story_n'] = 0
df.loc[df['story'].isin(s_list[3:6]), 'story_n'] = 1
df.loc[df['story'].isin(s_list[6:9]), 'story_n'] = 2
df.loc[df['story'].isin(s_list[9:12]), 'story_n'] = 3
df.loc[df['story'].isin(s_list[12:15]), 'story_n'] = 4
df.loc[df['story'].isin(s_list[15:18]), 'story_n'] = 5
df.loc[df['story'].isin(s_list[18:21]), 'story_n'] = 6

h_list = df.groupby('heating_type').agg({'price':'median'}).sort_values(by='price').index

df.loc[df['heating_type'].isin(h_list[:3]),'heating_type_n'] = 0
df.loc[df['heating_type'].isin(h_list[3:6]),'heating_type_n'] = 1
df.loc[df['heating_type'].isin(h_list[6:9]),'heating_type_n'] = 2
df.loc[df['heating_type'].isin(h_list[9:]),'heating_type_n'] = 3


#Data Transformation

df['building_age'] = df['building_age'].astype('int')

df['building_age'] = df['building_age'].astype(int)
df['story_building'] = df['story_building'].astype(int)
df['baths'] = df['baths'].astype(int)
df['beds'] = df['beds'].astype(int)
df['saloon'] = df['saloon'].astype(int)
df['neighborhood_d'] = df['neighborhood_d'].astype(int)

df['heating_type_n'] = df['heating_type_n'].fillna(0).astype(int)


#Generating New Features

df['area_ratio']= (df['net_area'] / df['total_rooms'] )* (df['dues'] + df['deposit'])

df['dd/rooms'] = (df['dues'] + df['deposit']) / df['total_rooms']

from sklearn.preprocessing import MinMaxScaler
mm = MinMaxScaler()
df['dd/rooms'] = mm.fit_transform(df[['dd/rooms']])

df.loc[df['owner']==0,'owner_n'] = 1 #I observed opposite of this relationship
df.loc[df['owner']==1,'owner_n'] = 0

df.loc[df['gross_area'] <= 50,'gross_area_bin'] = 0
df.loc[(df['gross_area'] > 50) &(df['gross_area'] <= 80),'gross_area_bin'] = 1
df.loc[(df['gross_area'] > 80) &(df['gross_area'] <= 100),'gross_area_bin'] = 2
df.loc[(df['gross_area'] > 100) &(df['gross_area'] <= 150),'gross_area_bin'] = 3
df.loc[(df['gross_area'] > 150) &(df['gross_area'] <= 190),'gross_area_bin'] = 4
df.loc[df['gross_area'] > 190,'gross_area_bin'] = 5


df['total_due'] = (df['story_building'] * df['dues'] + df['deposit'] * df['gross_area']) * df['neighborhood_d']

n_rooms = df.groupby(['neighborhood', 'total_rooms']).agg({'price': 'median'}).reset_index()
df = df.merge(n_rooms, on=['neighborhood', 'total_rooms'], how='left', suffixes=('', '_median'))
df.rename(columns={'price_median': 'n_rooms'}, inplace=True)


n_age = df.groupby(['neighborhood','building_age']).agg({'price':'median'}).reset_index()
df = df.merge(n_age,on=['neighborhood','building_age'],how='left',suffixes=('','_median'))
df.rename(columns={'price_median':'n_age'},inplace=True)

n_room = df.groupby(['neighborhood','Number_of_rooms']).agg({'price':'median'}).reset_index()
df = df.merge(n_room,on=['neighborhood','Number_of_rooms'],suffixes=('','_nr'))
df.rename(columns={'price_nr':'n_room'},inplace=True)


n_bstory= df.groupby(['neighborhood','story_building']).agg({'price':'median'}).reset_index()
df = df.merge(n_bstory,on=['neighborhood','story_building'],how='left',suffixes=('','_nb'))
df.rename(columns={'price_nb':'nb_story'},inplace=True)


nstory = df.groupby(['neighborhood','story']).agg({'price':'median'}).reset_index()
df = df.merge(nstory,on=['neighborhood','story'],how='left',suffixes=('','_ns'))
df.rename(columns={'price_ns':'ns'},inplace=True)

#Formulations

df['building_age_i'] = 1/ (df['building_age']+1)

df['story_loc'] = df['story_n'] / df['story_building']

df['beds/baths'] = df['beds'] / df['baths']

df['luxury_score'] = df['neighborhood_d'] + df['heating_type_n'] + df['building_age_i'] + df['beds/baths'] + df['story_loc'] + df['dd/rooms'] + df['owner_n'] + df['elevator'] + df['balconies']

IQR = df['price'].describe()['75%'] - df['price'].describe()['25%']
high = (df['price'].describe()['75%']) + (1.5 * IQR)

df.loc[df['price']> high,'price'] = high #Supressing outliers of dependent variable

y= df['price']

comparison =  ['dd/rooms','area_ratio','luxury_score','neighborhood_d','total_due','gross_area_bin','balconies','baths','elevator','furnishing','residential_complex','beds','saloon','n_room','n_rooms', 'n_age','n', 'a', 'p','nb_story','ns']

X = df[comparison]

# Creating Model

from sklearn.ensemble import  GradientBoostingRegressor

from sklearn.metrics import r2_score


GB = GradientBoostingRegressor()

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,
                                               test_size=0.2,
                                               random_state=42)

from sklearn.metrics import r2_score, mean_squared_error

GB = GB.fit(X_train,y_train)
# Test predictions
y_test_pred = GB.predict(X_test)

# Calculate Metrics
test_r2 = r2_score(y_test, y_test_pred)
test_rmse = mean_squared_error(y_test, y_test_pred)

print(f"Test R²: {test_r2:.3f}")
print(f"Test RMSE: {test_rmse:.3f}")


def custom_pipeline(dataframe,df):

    n = df.groupby('neighborhood')['price'].median()
    dataframe['n'] = dataframe['neighborhood'].map(n)

    a = df.groupby('building_age')['price'].median()
    dataframe['a'] = dataframe['building_age'].map(a)

    p = df.groupby('parking')['price'].median()
    dataframe['p'] = dataframe['parking'].map(p)

    n_list = df.groupby('neighborhood').agg({'price': 'median'}).sort_values(by='price', ascending=False).index

    dataframe.loc[dataframe['neighborhood'].isin(n_list[:5]), 'neighborhood_d'] = 10
    dataframe.loc[dataframe['neighborhood'].isin(n_list[5:10]), 'neighborhood_d'] = 9
    dataframe.loc[dataframe['neighborhood'].isin(n_list[10:15]), 'neighborhood_d'] = 8
    dataframe.loc[dataframe['neighborhood'].isin(n_list[15:20]), 'neighborhood_d'] = 7
    dataframe.loc[dataframe['neighborhood'].isin(n_list[20:25]), 'neighborhood_d'] = 6
    dataframe.loc[dataframe['neighborhood'].isin(n_list[25:30]), 'neighborhood_d'] = 5
    dataframe.loc[dataframe['neighborhood'].isin(n_list[30:35]), 'neighborhood_d'] = 4
    dataframe.loc[dataframe['neighborhood'].isin(n_list[35:40]), 'neighborhood_d'] = 3
    dataframe.loc[dataframe['neighborhood'].isin(n_list[40:45]), 'neighborhood_d'] = 2
    dataframe.loc[dataframe['neighborhood'].isin(n_list[45:]), 'neighborhood_d'] = 1

    s_list = df.groupby('story').agg({'price': 'median'}).sort_values(by='price').index
    dataframe.loc[dataframe['story'].isin(s_list[:3]), 'story_n'] = 0
    dataframe.loc[dataframe['story'].isin(s_list[3:6]), 'story_n'] = 1
    dataframe.loc[dataframe['story'].isin(s_list[6:9]), 'story_n'] = 2
    dataframe.loc[dataframe['story'].isin(s_list[9:12]), 'story_n'] = 3
    dataframe.loc[dataframe['story'].isin(s_list[12:15]), 'story_n'] = 4
    dataframe.loc[dataframe['story'].isin(s_list[15:18]), 'story_n'] = 5
    dataframe.loc[dataframe['story'].isin(s_list[18:21]), 'story_n'] = 6

    h_list = df.groupby('heating_type').agg({'price': 'median'}).sort_values(by='price').index

    dataframe.loc[df['heating_type'].isin(h_list[:3]), 'heating_type_n'] = 0
    dataframe.loc[df['heating_type'].isin(h_list[3:6]), 'heating_type_n'] = 1
    dataframe.loc[df['heating_type'].isin(h_list[6:9]), 'heating_type_n'] = 2
    dataframe.loc[df['heating_type'].isin(h_list[9:]), 'heating_type_n'] = 3
    # Data Transformation

    dataframe['building_age'] = dataframe['building_age'].astype('int')

    dataframe['building_age'] = dataframe['building_age'].astype(int)
    dataframe['story_building'] = dataframe['story_building'].astype(int)
    dataframe['baths'] = dataframe['baths'].astype(int)
    dataframe['beds'] = dataframe['beds'].astype(int)
    dataframe['saloon'] = dataframe['saloon'].astype(int)
    dataframe['neighborhood_d'] = dataframe['neighborhood_d'].astype(int)
    dataframe['story_n'] = df['story_n'].astype(int)

    dataframe['heating_type_n'] = dataframe['heating_type_n'].astype(int)


    #Generating New Features

    dataframe['area_ratio']= (dataframe['net_area'] / dataframe['total_rooms'] )* (dataframe['dues'] + dataframe['deposit'])

    dataframe['dd/rooms'] = (dataframe['dues'] + dataframe['deposit']) / dataframe['total_rooms']

    dataframe['dd/rooms'] = (dataframe['dues'] + dataframe['deposit']) / dataframe['total_rooms']

    dataframe['dd/rooms'] = mm.fit_transform(dataframe[['dd/rooms']])

    dataframe.loc[dataframe['owner'] == 0, 'owner_n'] = 1  # I observed opposite of this relationship
    dataframe.loc[dataframe['owner'] == 1, 'owner_n'] = 0

    dataframe.loc[dataframe['gross_area'] <= 50, 'gross_area_bin'] = 0
    dataframe.loc[(dataframe['gross_area'] > 50) & (dataframe['gross_area'] <= 80), 'gross_area_bin'] = 1
    dataframe.loc[(dataframe['gross_area'] > 80) & (dataframe['gross_area'] <= 100), 'gross_area_bin'] = 2
    dataframe.loc[(dataframe['gross_area'] > 100) & (dataframe['gross_area'] <= 150), 'gross_area_bin'] = 3
    dataframe.loc[(dataframe['gross_area'] > 150) & (dataframe['gross_area'] <= 190), 'gross_area_bin'] = 4
    dataframe.loc[dataframe['gross_area'] > 190, 'gross_area_bin'] = 5

    dataframe['total_due'] = (dataframe['story_building'] * dataframe['dues'] + dataframe['deposit'] * dataframe['gross_area']) * dataframe['neighborhood_d']

    n_rooms = df.groupby(['neighborhood', 'total_rooms'])['price'].median().reset_index()
    n_rooms.rename(columns={'price':'n_rooms'},inplace=True)
    dataframe = dataframe.merge(n_rooms, on=['neighborhood', 'total_rooms'], how='left')

    n_age = df.groupby(['neighborhood', 'building_age'])['price'].median().reset_index()
    n_age.rename(columns={'price':'n_age'},inplace=True)
    dataframe = dataframe.merge(n_age, on= ['neighborhood', 'building_age'],how='left')

    n_room = df.groupby(['neighborhood', 'Number_of_rooms'])['price'].median().reset_index()
    n_room.rename(columns={'price':'n_room'},inplace=True)
    dataframe = dataframe.merge(n_room, on= ['neighborhood', 'Number_of_rooms'],how='left')
    dataframe.fillna(0)

    n_bstory = df.groupby(['neighborhood', 'story_building'])['price'].median().reset_index()
    n_bstory.rename(columns={'price': 'nb_story'}, inplace=True)
    dataframe = dataframe.merge(n_bstory, on= ['neighborhood', 'story_building'],how='left')

    nstory = df.groupby(['neighborhood', 'story'])['price'].median().reset_index()
    nstory.rename(columns={'price':'ns'},inplace=True)
    dataframe = dataframe.merge(nstory, on=['neighborhood', 'story'], how='left')

    dataframe['story_loc'] = dataframe['story_n'] / dataframe['story_building']

    # Formulations

    dataframe['building_age_i'] = 1 / (dataframe['building_age'] + 1)
    dataframe['beds/baths'] = dataframe['beds'] / dataframe['baths']
    dataframe['luxury_score'] = dataframe['neighborhood_d'] + dataframe['heating_type_n'] + dataframe['building_age_i'] + dataframe['beds/baths'] + dataframe['story_loc'] + dataframe['dd/rooms'] + dataframe['owner_n'] + dataframe['elevator'] + dataframe['balconies']

    dataframe.fillna(0)
    return dataframe



#sadece Streamlit kaldı.

import streamlit as st


#'story', 'story_building','heating_type'
def price(neighborhood,gross_area,net_area,building_age,story, story_building,heating_type,baths,balconies,elevator,parking,furnishing,residential_complex,dues,deposit,owner,beds,saloon,total_rooms):
    input_data = pd.DataFrame({
        'neighborhood':[neighborhood],
        'gross_area':[gross_area],
        'net_area':[net_area],
        'building_age':[building_age],
        'story':[story],
        'story_building':[story_building],
        'heating_type':[heating_type],
        'baths':[baths],
        'balconies':[balconies],
        'elevator':[elevator],
        'parking':[parking],
        'furnishing':[furnishing],
        'residential_complex':[residential_complex],
        'dues':[dues],
        'deposit':[deposit],
        'owner':[owner],
        'beds':[beds],
        'saloon':[saloon],
        'total_rooms':[total_rooms],
        'Number_of_rooms': [Number_of_rooms]

    })

    features = ['dd/rooms','area_ratio','luxury_score','neighborhood_d','total_due',
                'gross_area_bin','balconies','baths','elevator','furnishing',
                'residential_complex','beds','saloon','n_room','n_rooms','n_age',
                'n','a','p','nb_story','ns']

    X_input = custom_pipeline(df=df, dataframe=input_data)[features]
    #print(X_input[features])
    #print(X_input.shape)
    if X_input.shape[0] == 1:
        X_input = X_input.values.reshape(1, -1)
    prediction = GB.predict(X_input)
    return prediction


st.title("Antalya Muratpaşa Emlak Fiyat Tahmin Yapay Zeka")
st.write("Ev'in özelliklerini seçin")
neighborhood = st.selectbox("Mahalle",df['neighborhood'].unique())
gross_area = st.number_input('Brüt Alan',25,600)
net_area=st.number_input('Net Alan',20,550)
Number_of_rooms=st.number_input("Toplam Oda Sayısı",1,8)
building_age=st.selectbox("Bina Yaşı",df['building_age'].unique())
story = st.selectbox("Dairenin Bulunduğu kat",df['story'].unique())
story_building = st.selectbox("Bina kat sayısı",df['story_building'].unique())
heating_type = st.selectbox("Daire Isıtma Yöntemi",df['heating_type'].unique())
baths=st.number_input("Banyo Sayısı",1,5)
balconies=st.number_input("Balkon Sayısı",1,10)
elevator=st.selectbox("Asansör Durumu (Varsa 1 yoksa 0)",df['elevator'].unique())
parking=st.selectbox("Park yeri)",df['parking'].unique())
furnishing=st.selectbox("Eşya durumu",df['furnishing'].unique())
residential_complex=st.selectbox("Site içerisinde mi? (Varsa 1 yoksa 0)",df['residential_complex'].unique())
dues=st.number_input('Aidat',0,100000)
deposit=st.number_input('Depozito',0,500000)
owner=st.selectbox("Sahibi Evde Oturuyor mu?(Varsa 1 yoksa 0)",df['owner'].unique())
beds=st.selectbox("Oda Sayısı",df['beds'].unique())
saloon=st.selectbox("Salon Sayısı",df['saloon'].unique())
total_rooms = saloon + beds
Number_of_rooms = str(beds)+'+'+ str(saloon)


def aiyazı(pred):
    Metin = f"Merhaba verdiğiniz özelliklere göre evin tahmini kira değeri {pred} TL dir. Bu tahmin bu verilere göre yapılmış olup. Daha fazla  veriyle daha iyi sonuçlar elde etmak mümkündür.Daha fazla bilgi için cagandemirmr.com dan Çağan Demir le iletişime geçebilirsiniz."
    for word in Metin.split(" "):
        yield word + " "
        time.sleep(0.02)

if st.button("Tahmin"):
    pred = price(neighborhood,gross_area,net_area,building_age,story, story_building,heating_type,baths,balconies,elevator,parking,furnishing,residential_complex,dues,deposit,owner,beds,saloon,total_rooms)

    st.write_stream(aiyazı(pred[0]))






