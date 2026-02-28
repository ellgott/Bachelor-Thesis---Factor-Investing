from V1_class import RidgeModel

parametres = ['EXCHCD','SICCD','NCUSIP','TICKER', 'VOL','RET','BID','ASK','CFACPR'] # Måste matcha exakt rubriker i CRSP - kolla datafilen
time_span = ['2017-01-31', '2023-02-28'] # Måste matcha exakta datum - hitta två datum under dates (i CRSP) som du vill hämta emellan
dt = 3 # Hur många månader fram ska modellen förutspå?

Test = RidgeModel() # initierar modell - nu har vi ett klassobjekt som heter Test!

Test.chooseParametres(parametres, time_span, dt)

# Testar matris- och array-konstruktionen: Använder bara de angivna parametrar som kan konverteras till floats!
# Kan också hämta ut matris av alla parametrar (dvs inte på float-form)
Test.buildFloatMatrice() 

print('Vår matris:')
print(Test.float_X) # Visar hur vår matris ser ut

print('Korrekta mätvärden:')
print(Test.float_y[:100]) # Printar bara 100 första y-värdena

print(f'Matris-size: {Test.float_X.shape}') # Jämför size
print(f'y-size: {len(Test.float_y)}')
