import langchain_helper as helper
import streamlit as st

st.title("Pet Name Generator")

animal_type = st.sidebar.selectbox("Select Animal Type", ["dog", "cat", "bird", "fish", "horse"])
pet_color = st.sidebar.text_input("Enter Pet Color")

if st.button("Generate Pet Name"):
    response = helper.gen_pet_name(animal_type, pet_color)
    st.write(response)

# if __name__ == "__main__":
#     helper.gen_pet_name("dog", "black")

# streamlit run main.py

