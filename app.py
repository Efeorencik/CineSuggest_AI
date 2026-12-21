import streamlit as st
import pandas as pd
import os

# Sayfa Ayarları
st.set_page_config(page_title="Film Öneri Sistemi", layout="wide")

@st.cache_data
def get_processed_data():
    # Hatalı os.path.join yapısını kaldırdık, doğrudan temizlenmiş tek ana dosyayı okuyoruz
    file_path = r'C:/Users/efeor/Desktop/PROJECTS/CineSuggest AI/Data/merged_cleaned_movies.csv'
    
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        return df
    else:
        # Eğer ilk kısım bir sebeple çalışmadıysa veya dosya yoksa ham dosyaları birleştiren yedek plan:
        base_path = r'C:/Users/efeor/Desktop/PROJECTS/CineSuggest AI/Data/'
        movie = pd.read_csv(os.path.join(base_path, 'movie.csv'))
        tag = pd.read_csv(os.path.join(base_path, 'tag.csv'))
        link = pd.read_csv(os.path.join(base_path, 'link.csv'))
        genome_tags = pd.read_csv(os.path.join(base_path, 'genome_tags.csv'))
        
        merged_df = pd.merge(movie, link, on='movieId', how='inner')
        merged_df = pd.merge(merged_df, tag, on='movieId', how='left')
        merged_df = pd.merge(merged_df, genome_tags, on='tag', how='left')
        
        merged_df.drop_duplicates(inplace=True)
        merged_df['tag'] = merged_df['tag'].fillna('no tag')
        merged_df['tagId'] = merged_df['tagId'].fillna(-1).astype(int)
        merged_df['title'] = merged_df['title'].str.strip()
        return merged_df

def get_recommendations(df, user_id, n=10):
    user_data = df[df['userId'] == user_id]
    if user_data.empty:
        popular = df.groupby('title').size().sort_values(ascending=False).head(n)
        return popular.index.tolist(), "Popüler Filmler (Yeni Kullanıcı)"
    
    top_genre = user_data['genres'].str.split('|').explode().mode()[0]
    recommendations = df[df['genres'].str.contains(top_genre)]
    recommendations = recommendations[~recommendations['movieId'].isin(user_data['movieId'])]
    res = recommendations.groupby('title').size().sort_values(ascending=False).head(n)
    return res.index.tolist(), f"Size Özel ({top_genre})"

def main():
    st.title("🎬 Akıllı Film Öneri Sistemi")
    
    try:
        df = get_processed_data()
        
        st.sidebar.header("Kullanıcı Girişi")
        user_id = st.sidebar.number_input("User ID Giriniz:", min_value=1, value=1741)
        
        if st.sidebar.button("Önerileri Göster"):
            rec_list, method = get_recommendations(df, user_id)
            st.subheader(f"User {user_id} İçin Öneriler")
            st.caption(f"Yöntem: {method}")
            
            cols = st.columns(2)
            for i, movie in enumerate(rec_list):
                with cols[i % 2]:
                    st.success(f"**{i+1}.** {movie}")
                    
    except Exception as e:
        st.error(f"Hata oluştu: {e}")

if __name__ == "__main__":
    main()