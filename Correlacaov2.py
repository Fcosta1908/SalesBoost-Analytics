import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder, PowerTransformer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.feature_selection import RFE, SelectKBest, f_regression
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.pipeline import Pipeline
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Configuração inicial do Streamlit
st.set_page_config(page_title="Análise Estratégica de Vendas", layout="wide", page_icon="📊")
st.title("📈 Plataforma de Inteligência de Vendas")

# Funções utilitárias avançadas
def check_multicollinearity(df, threshold=5):
    """Verifica multicolinearidade usando VIF"""
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) < 2:
        return pd.DataFrame()
    
    vif_data = pd.DataFrame()
    vif_data["feature"] = numeric_df.columns
    vif_data["VIF"] = [variance_inflation_factor(numeric_df.values, i) 
                       for i in range(len(numeric_df.columns))]
    return vif_data[vif_data.VIF > threshold]

def time_series_analysis(df, date_col, value_col):
    """Análise de séries temporais se dados temporais existirem"""
    try:
        df[date_col] = pd.to_datetime(df[date_col])
        df.set_index(date_col, inplace=True)
        resample_df = df.resample('M')[value_col].mean().ffill()
        
        # Decomposição temporal
        decomposition = seasonal_decompose(resample_df, model='additive', period=12)
        
        # Plot usando Plotly
        fig = make_subplots(rows=4, cols=1, subplot_titles=('Observado', 'Tendência', 'Sazonalidade', 'Resíduo'))
        
        fig.add_trace(go.Scatter(x=resample_df.index, y=resample_df, name='Observado'), row=1, col=1)
        fig.add_trace(go.Scatter(x=decomposition.trend.index, y=decomposition.trend, name='Tendência'), row=2, col=1)
        fig.add_trace(go.Scatter(x=decomposition.seasonal.index, y=decomposition.seasonal, name='Sazonalidade'), row=3, col=1)
        fig.add_trace(go.Scatter(x=decomposition.resid.index, y=decomposition.resid, name='Resíduo'), row=4, col=1)
        
        fig.update_layout(height=800, title_text="Decomposição Temporal das Vendas", showlegend=False)
        return fig
    except Exception as e:
        st.warning(f"Não foi possível realizar análise temporal: {str(e)}")
        return None

def optimal_bin_size(data):
    """Calcula o número ótimo de bins usando a regra de Freedman-Diaconis"""
    q75, q25 = np.percentile(data, [75, 25])
    iqr = q75 - q25
    h = 2 * iqr * (len(data) ** (-1/3))
    bins = int((data.max() - data.min()) / h) if h > 0 else 20
    return max(5, min(bins, 50))

# 1. Carregamento e Análise Exploratória Avançada
@st.cache_data
def load_data():
    data = pd.read_csv(r"C:\Users\Fcost\Downloads\base_ficticia_vendas.csv")
    
    # Verificar e converter datas automaticamente
    date_cols = [col for col in data.columns if 'data' in col.lower() or 'date' in col.lower()]
    for col in date_cols:
        try:
            data[col] = pd.to_datetime(data[col])
        except:
            pass
    
    # Tratamento inteligente de colunas categóricas
    categorical_cols = data.select_dtypes(include=['object', 'category']).columns
    
    for col in categorical_cols:
        # Se for uma coluna com poucas categorias (até 20)
        if data[col].nunique() <= 20:
            # Verificar se pode ser ordinal
            if data[col].str.isnumeric().any():
                data[col] = pd.to_numeric(data[col], errors='ignore')
            else:
                # Codificar mantendo a ordem se parecer ordinal
                if data[col].str.match(r'^\d+ - .+$').any():
                    data[col] = data[col].str.extract(r'^(\d+) - .+$')[0].astype(float)
                else:
                    # One-Hot Encoding para categorias sem ordem
                    dummies = pd.get_dummies(data[col], prefix=col, drop_first=True)
                    data = pd.concat([data.drop(col, axis=1), dummies], axis=1)
        else:
            # Para colunas com muitas categorias, usar frequência ou target encoding
            if 'Vendas' in data.columns and np.issubdtype(data['Vendas'].dtype, np.number):
                # Target encoding para colunas com muitas categorias
                encoding_map = data.groupby(col)['Vendas'].mean().to_dict()
                data[col] = data[col].map(encoding_map)
            else:
                # Se não houver target, usar frequência
                freq_encoding = data[col].value_counts(normalize=True).to_dict()
                data[col] = data[col].map(freq_encoding)
    
    return data

def advanced_handle_outliers(df, columns=None, method='IQR'):
    """Tratamento avançado de outliers com múltiplos métodos"""
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns
    
    df_clean = df.copy()
    
    for col in columns:
        if method == 'IQR':
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
        elif method == 'Z-score':
            z_scores = stats.zscore(df[col])
            df_clean = df_clean[(np.abs(z_scores) < 3)]
        elif method == 'MAD':
            median = df[col].median()
            mad = stats.median_absolute_deviation(df[col])
            lower_bound = median - 3 * mad
            upper_bound = median + 3 * mad
            df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
    
    return df_clean

def distribution_analysis(df, column):
    """Análise detalhada de distribuição com testes estatísticos"""
    data = df[column].dropna()
    
    # Teste de normalidade
    k2, p_value = stats.normaltest(data)
    is_normal = p_value > 0.05
    
    # Estatísticas descritivas
    stats_df = pd.DataFrame({
        'Estatística': ['Média', 'Mediana', 'Desvio Padrão', 'Assimetria', 'Curtose', 'Normalidade (p-value)'],
        'Valor': [data.mean(), data.median(), data.std(), 
                 stats.skew(data), stats.kurtosis(data), p_value]
    })
    
    # Plot avançado
    fig = make_subplots(rows=2, cols=2, 
                       subplot_titles=(f'Distribuição de {column}',
                                      'Boxplot',
                                      'QQ-Plot',
                                      'Histograma Cumulativo'))
    
    # Histograma com curva KDE
    fig.add_trace(go.Histogram(x=data, nbinsx=optimal_bin_size(data), 
                              name='Histograma', opacity=0.75), row=1, col=1)
    
    if is_normal:
        # Adicionar curva normal se os dados forem normais
        x = np.linspace(data.min(), data.max(), 100)
        pdf = stats.norm.pdf(x, data.mean(), data.std())
        fig.add_trace(go.Scatter(x=x, y=pdf, mode='lines', 
                               name='Distribuição Normal'), row=1, col=1)
    
    # Boxplot
    fig.add_trace(go.Box(y=data, name=column, boxpoints='outliers'), row=1, col=2)
    
    # QQ-Plot
    qq = stats.probplot(data, dist="norm")
    theoretical = qq[0][0]
    sample = qq[0][1]
    fig.add_trace(go.Scatter(x=theoretical, y=sample, mode='markers',
                           name='QQ-Plot'), row=2, col=1)
    
    # Linha de referência para QQ-Plot
    fig.add_trace(go.Scatter(x=[theoretical.min(), theoretical.max()],
                           y=[theoretical.min(), theoretical.max()],
                           mode='lines', name='Linha de Referência'), row=2, col=1)
    
    # Histograma cumulativo
    fig.add_trace(go.Histogram(x=data, cumulative_enabled=True,
                             nbinsx=optimal_bin_size(data), name='Cumulativo'), row=2, col=2)
    
    fig.update_layout(height=800, title_text=f"Análise de Distribuição para {column}",
                    showlegend=True)
    
    return stats_df, fig, is_normal

def exploratory_analysis(df):
    st.subheader("🔍 Análise Exploratória Avançada")
    
    # Seletor de colunas
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    selected_cols = st.multiselect("Selecione colunas para análise detalhada:", 
                                 numeric_cols, default=numeric_cols[:3] if len(numeric_cols) > 0 else [])
    
    # Análise de distribuição para cada coluna selecionada
    for col in selected_cols:
        with st.expander(f"Análise Detalhada: {col}", expanded=False):
            stats_df, fig, is_normal = distribution_analysis(df, col)
            
            st.write(f"**Teste de Normalidade:** {'Normal' if is_normal else 'Não Normal'} (p-value = {stats_df.loc[5, 'Valor']:.4f})")
            st.dataframe(stats_df.style.format({'Valor': '{:.4f}'}), use_container_width=True)
            st.plotly_chart(fig, use_container_width=True)
    
    # Análise multivariada
    st.write("## Análise Multivariada")
    
    col1, col2 = st.columns(2)
    
    with col1:
        x_axis = st.selectbox("Eixo X:", numeric_cols, index=0)
    with col2:
        y_axis = st.selectbox("Eixo Y:", numeric_cols, index=min(1, len(numeric_cols)-1))
    
    color_col = st.selectbox("Colorir por:", [None] + list(df.select_dtypes(exclude=[np.number]).columns))
    
    fig = px.scatter(df, x=x_axis, y=y_axis, color=color_col, 
                    marginal_x="box", marginal_y="box",
                    trendline="lowess", hover_data=df.columns)
    st.plotly_chart(fig, use_container_width=True)
    
    # Tratamento de outliers avançado
    st.write("## Tratamento Avançado de Outliers")
    outlier_cols = st.multiselect("Selecione colunas para tratamento de outliers:", 
                                numeric_cols, default=numeric_cols[:1] if len(numeric_cols) > 0 else [])
    
    if outlier_cols:
        method = st.radio("Método de tratamento:", ['IQR', 'Z-score', 'MAD'], index=0)
        
        before_shape = df.shape[0]
        df_clean = advanced_handle_outliers(df, outlier_cols, method)
        after_shape = df_clean.shape[0]
        
        st.write(f"Registros antes: {before_shape} | Registros após: {after_shape} | Removidos: {before_shape - after_shape}")
        
        if st.button("Visualizar Comparação"):
            for col in outlier_cols:
                fig = make_subplots(rows=1, cols=2, subplot_titles=('Antes', 'Depois'))
                
                fig.add_trace(go.Box(y=df[col], name='Antes'), row=1, col=1)
                fig.add_trace(go.Box(y=df_clean[col], name='Depois'), row=1, col=2)
                
                fig.update_layout(title_text=f"Comparação de Outliers - {col}")
                st.plotly_chart(fig, use_container_width=True)
        
        return df_clean
    
    return df

# 2. Análise de Correlação Avançada
def advanced_correlation_analysis(df):
    st.subheader("📊 Análise de Correlação Avançada")
    
    numeric_df = df.select_dtypes(include=[np.number])
    
    if len(numeric_df.columns) < 2:
        st.warning("Não há colunas numéricas suficientes para análise de correlação.")
        return
    
    # Matriz de correlação avançada
    corr_method = st.selectbox("Método de correlação:", 
                              ['Pearson', 'Spearman', 'Kendall'])
    
    if corr_method == 'Pearson':
        corr = numeric_df.corr(method='pearson')
    elif corr_method == 'Spearman':
        corr = numeric_df.corr(method='spearman')
    else:
        corr = numeric_df.corr(method='kendall')
    
    # Heatmap interativo
    fig = px.imshow(corr, text_auto=True, aspect="auto", 
                   color_continuous_scale='RdBu_r', 
                   zmin=-1, zmax=1,
                   labels=dict(color="Correlação"))
    fig.update_layout(title="Matriz de Correlação", height=800)
    st.plotly_chart(fig, use_container_width=True)
    
    # Análise de correlação com Vendas
    if 'Vendas' in numeric_df.columns:
        st.write("## Análise de Drivers de Vendas")
        
        # Selecionar apenas correlações significativas
        significant_corr = corr['Vendas'][abs(corr['Vendas']) > 0.3].drop('Vendas', errors='ignore')
        
        if not significant_corr.empty:
            st.write("**Principais Variáveis Correlacionadas com Vendas (|r| > 0.3):**")
            fig = px.bar(significant_corr.sort_values(), 
                         orientation='h', 
                         labels={'value': 'Correlação', 'index': 'Variável'},
                         title="Correlação com Vendas")
            st.plotly_chart(fig, use_container_width=True)
            
            # Análise de relações não lineares
            st.write("### Análise de Relações Não Lineares")
            selected_var = st.selectbox("Selecione a variável para análise detalhada:", 
                                      significant_corr.index)
            
            # Plot de dispersão com curva LOWESS
            fig = px.scatter(df, x=selected_var, y='Vendas', 
                            trendline="lowess",
                            title=f"Relação entre {selected_var} e Vendas")
            st.plotly_chart(fig, use_container_width=True)
            
            # Análise por quantis
            st.write("### Análise por Quantis")
            quantiles = st.slider("Número de quantis:", 3, 10, 4)
            
            df['Quantil'] = pd.qcut(df[selected_var], q=quantiles, duplicates='drop')
            quantile_analysis = df.groupby('Quantil')['Vendas'].agg(['mean', 'count'])
            
            fig = px.bar(quantile_analysis, x=quantile_analysis.index.astype(str), y='mean',
                        labels={'x': 'Quantil', 'y': 'Média de Vendas'},
                        title="Média de Vendas por Quantil")
            st.plotly_chart(fig, use_container_width=True)
            
            # Sugestões para CRM/discadores
            st.write("### Sugestões para CRM/Discadores")
            
            top_pos = significant_corr.nlargest(3).index
            top_neg = significant_corr.nsmallest(3).index
            
            st.write("**Variáveis com Maior Impacto Positivo:**")
            for var in top_pos:
                st.write(f"- **{var}**: Aumentar esta variável pode levar a maiores vendas. "
                        f"Considere estratégias para melhorar {var.lower()} nos clientes/produtos com baixo desempenho.")
            
            st.write("\n**Variáveis com Maior Impacto Negativo:**")
            for var in top_neg:
                st.write(f"- **{var}**: Reduzir esta variável pode aumentar as vendas. "
                        f"Analise oportunidades para minimizar {var.lower()}.")
        else:
            st.warning("Nenhuma variável com correlação significativa (|r| > 0.3) encontrada com Vendas.")
    
    # Análise de multicolinearidade
    st.write("## Análise de Multicolinearidade")
    vif_threshold = st.slider("Limite de VIF para alerta:", 5, 20, 10)
    multicollinearity = check_multicollinearity(numeric_df, vif_threshold)
    
    if not multicollinearity.empty:
        st.warning("⚠️ Multicolinearidade detectada nas seguintes variáveis:")
        st.dataframe(multicollinearity.style.format({'VIF': '{:.2f}'}))
        
        st.write("**Recomendações:**")
        st.write("- Considere remover uma das variáveis altamente correlacionadas")
        st.write("- Utilize técnicas de redução de dimensionalidade como PCA")
        st.write("- Combine as variáveis correlacionadas em um índice composto")
    else:
        st.success("✅ Nenhuma multicolinearidade significativa detectada.")

# 3. Clusterização Avançada
def advanced_clustering(df):
    st.subheader("🔮 Segmentação Avançada de Clientes/Produtos")
    
    if 'Vendas' not in df.columns or not np.issubdtype(df['Vendas'].dtype, np.number):
        st.error("Coluna 'Vendas' não encontrada ou não é numérica.")
        return df
    
    positive_sales = df[df['Vendas'] > 0].copy()
    
    if len(positive_sales) < 10:
        st.error("Não há dados suficientes para clusterização.")
        return df
    
    # Seleção de features
    numeric_cols = positive_sales.select_dtypes(include=[np.number]).columns
    default_features = ['Preco', 'Marketing', 'Estoque', 'Satisfacao_Cliente', 'Desconto']
    available_features = [col for col in default_features if col in numeric_cols]
    
    if not available_features:
        available_features = list(numeric_cols.drop('Vendas', errors='ignore'))[:5]
    
    selected_features = st.multiselect("Selecione variáveis para clusterização:", 
                                     numeric_cols.drop('Vendas', errors='ignore'),
                                     default=available_features)
    
    if not selected_features:
        st.warning("Selecione pelo menos uma variável para clusterização.")
        return positive_sales
    
    X = positive_sales[selected_features]
    
    # Pré-processamento avançado
    preprocess_method = st.selectbox("Método de pré-processamento:", 
                                   ['StandardScaler', 'PowerTransformer', 'RobustScaler', 'MinMaxScaler'])
    
    if preprocess_method == 'StandardScaler':
        scaler = StandardScaler()
    elif preprocess_method == 'PowerTransformer':
        scaler = PowerTransformer(method='yeo-johnson')
    elif preprocess_method == 'RobustScaler':
        from sklearn.preprocessing import RobustScaler
        scaler = RobustScaler()
    else:
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
    
    X_scaled = scaler.fit_transform(X)
    
    # Seleção de algoritmo de clusterização
    algorithm = st.selectbox("Algoritmo de Clusterização:", 
                           ['K-Means', 'DBSCAN', 'Agglomerative'])
    
    if algorithm == 'K-Means':
        # Método do cotovelo para determinar número ótimo de clusters
        wcss = []
        max_clusters = min(10, len(positive_sales)-1)
        
        for i in range(1, max_clusters+1):
            kmeans = KMeans(n_clusters=i, random_state=42)
            kmeans.fit(X_scaled)
            wcss.append(kmeans.inertia_)
        
        fig = px.line(x=range(1, max_clusters+1), y=wcss, 
                     labels={'x': 'Número de Clusters', 'y': 'WCSS'},
                     title='Método do Cotovelo')
        fig.add_vline(x=np.argmin(np.diff(wcss)) + 2, line_dash="dash")
        st.plotly_chart(fig, use_container_width=True)
        
        n_clusters = st.slider("Número de clusters:", 2, max_clusters, 
                              min(max_clusters, 4))
        
        clusterer = KMeans(n_clusters=n_clusters, random_state=42)
    
    elif algorithm == 'DBSCAN':
        eps = st.slider("EPS (distância máxima entre pontos):", 0.1, 2.0, 0.5, 0.1)
        min_samples = st.slider("Min Samples (mínimo de pontos por cluster):", 
                               2, 20, 5)
        clusterer = DBSCAN(eps=eps, min_samples=min_samples)
    else:
        from sklearn.cluster import AgglomerativeClustering
        n_clusters = st.slider("Número de clusters:", 2, 10, 4)
        clusterer = AgglomerativeClustering(n_clusters=n_clusters)
    
    # Aplicar clusterização
    clusters = clusterer.fit_predict(X_scaled)
    positive_sales['Cluster'] = clusters
    
    # Visualização dos clusters
    st.write("## Visualização dos Clusters")
    
    if len(selected_features) >= 2:
        # Gráfico 2D/3D dos clusters
        dim = st.radio("Dimensão da visualização:", [2, 3])
        
        if dim == 2:
            fig = px.scatter(positive_sales, x=selected_features[0], y=selected_features[1],
                            color='Cluster', hover_data=selected_features,
                            title="Visualização 2D dos Clusters")
        else:
            if len(selected_features) >= 3:
                fig = px.scatter_3d(positive_sales, x=selected_features[0], y=selected_features[1],
                                  z=selected_features[2], color='Cluster',
                                  title="Visualização 3D dos Clusters")
            else:
                st.warning("Selecione pelo menos 3 features para visualização 3D")
                fig = px.scatter(positive_sales, x=selected_features[0], y=selected_features[1],
                               color='Cluster', title="Visualização 2D dos Clusters")
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Análise de perfil dos clusters
    st.write("## Perfil dos Clusters")
    
    cluster_stats = positive_sales.groupby('Cluster')[selected_features + ['Vendas']].agg(['mean', 'count'])
    st.dataframe(cluster_stats.style.background_gradient(cmap='Blues'), use_container_width=True)
    
    # Sugestões estratégicas por cluster
    st.write("## Recomendações por Cluster")
    
    for cluster in sorted(positive_sales['Cluster'].unique()):
        cluster_data = positive_sales[positive_sales['Cluster'] == cluster]
        cluster_size = len(cluster_data)
        cluster_share = cluster_size / len(positive_sales) * 100
        
        st.write(f"### Cluster {cluster} ({cluster_size} registros, {cluster_share:.1f}%)")
        
        # Identificar características distintivas
        cluster_mean = cluster_data[selected_features].mean()
        overall_mean = positive_sales[selected_features].mean()
        diff = (cluster_mean - overall_mean) / overall_mean * 100
        
        top_features = diff.abs().nlargest(3).index
        for feature in top_features:
            direction = "acima" if diff[feature] > 0 else "abaixo"
            st.write(f"- **{feature}**: {abs(diff[feature]):.1f}% {direction} da média")
        
        # Sugestões específicas
        st.write("**Oportunidades:**")
        if 'Satisfacao_Cliente' in top_features and diff['Satisfacao_Cliente'] < 0:
            st.write("- Implementar programas de fidelização para melhorar satisfação")
        if 'Marketing' in top_features and diff['Marketing'] < 0:
            st.write("- Aumentar investimento em marketing para este segmento")
        if 'Desconto' in top_features and diff['Desconto'] > 0:
            st.write("- Reduzir dependência de descontos para este grupo")
        
        st.write("---")
    
    return positive_sales

# 4. Modelagem Preditiva Avançada
def advanced_predictive_modeling(df):
    st.subheader("🧠 Modelagem Preditiva Avançada")
    
    if 'Vendas' not in df.columns or not np.issubdtype(df['Vendas'].dtype, np.number):
        st.error("Coluna 'Vendas' não encontrada ou não é numérica.")
        return
    
    # Preparar dados
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    features = [col for col in numeric_cols if col != 'Vendas']
    
    if not features:
        st.error("Nenhuma feature disponível para modelagem.")
        return
    
    X = df[features]
    y = df['Vendas']
    
    # Seleção de features
    st.write("### Seleção de Variáveis")
    
    feature_selection = st.selectbox("Método de seleção de features:", 
                                   ['Todas', 'Correlação', 'RFE', 'SelectKBest'])
    
    if feature_selection == 'Correlação':
        threshold = st.slider("Limite de correlação com Vendas:", 0.1, 0.9, 0.3)
        corr_with_target = X.corrwith(y).abs()
        selected_features = corr_with_target[corr_with_target > threshold].index.tolist()
    elif feature_selection == 'RFE':
        n_features = st.slider("Número de features para selecionar:", 1, len(features), min(5, len(features)))
        estimator = RandomForestRegressor(random_state=42)
        selector = RFE(estimator, n_features_to_select=n_features)
        selector.fit(X, y)
        selected_features = X.columns[selector.support_].tolist()
    elif feature_selection == 'SelectKBest':
        n_features = st.slider("Número de features para selecionar:", 1, len(features), min(5, len(features)))
        selector = SelectKBest(f_regression, k=n_features)
        selector.fit(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
    else:
        selected_features = features
    
    st.write(f"**Features selecionadas:** {', '.join(selected_features)}")
    
    X = df[selected_features]
    
    # Seleção de modelo
    st.write("### Seleção de Modelo")
    
    model_choice = st.selectbox("Escolha o modelo:", 
                              ['Random Forest', 'Gradient Boosting', 'ElasticNet', 'Lasso'])
    
    # Configurações do modelo
    if model_choice == 'Random Forest':
        n_estimators = st.slider("Número de árvores:", 50, 500, 100)
        max_depth = st.slider("Profundidade máxima:", 3, 20, 5)
        model = RandomForestRegressor(n_estimators=n_estimators, 
                                    max_depth=max_depth, 
                                    random_state=42)
    elif model_choice == 'Gradient Boosting':
        n_estimators = st.slider("Número de estimadores:", 50, 500, 100)
        learning_rate = st.slider("Taxa de aprendizado:", 0.01, 0.5, 0.1)
        model = GradientBoostingRegressor(n_estimators=n_estimators,
                                        learning_rate=learning_rate,
                                        random_state=42)
    elif model_choice == 'ElasticNet':
        alpha = st.slider("Alpha (força de regularização):", 0.01, 10.0, 1.0)
        l1_ratio = st.slider("L1 ratio (mix L1/L2):", 0.0, 1.0, 0.5)
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
    else:
        alpha = st.slider("Alpha (força de regularização):", 0.01, 10.0, 1.0)
        model = Lasso(alpha=alpha, random_state=42)
    
    # Validação cruzada
    cv_folds = st.slider("Número de folds para validação cruzada:", 3, 10, 5)
    
    # Pipeline de modelagem
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])
    
    # Treinar e avaliar modelo
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    # Métricas de avaliação
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Validação cruzada
    cv_scores = cross_val_score(pipeline, X, y, cv=cv_folds, scoring='r2')
    avg_cv_r2 = cv_scores.mean()
    
    # Mostrar resultados
    st.write("### Resultados do Modelo")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("RMSE", f"{rmse:.2f}")
    col2.metric("MAE", f"{mae:.2f}")
    col3.metric("R² (Teste)", f"{r2:.2f}")
    
    st.metric("R² Média Validação Cruzada", f"{avg_cv_r2:.2f}")
    
    # Plot de valores reais vs previstos
    fig = px.scatter(x=y_test, y=y_pred, 
                    labels={'x': 'Vendas Reais', 'y': 'Vendas Previstas'},
                    trendline="lowess",
                    title="Valores Reais vs Previstos")
    fig.add_shape(type="line", x0=y_test.min(), y0=y_test.min(),
                 x1=y_test.max(), y1=y_test.max(),
                 line=dict(color="Red", width=2, dash="dot"))
    st.plotly_chart(fig, use_container_width=True)
    
    # Importância das features
    if hasattr(model, 'feature_importances_'):
        st.write("### Importância das Variáveis")
        feature_importance = pd.DataFrame({
            'Feature': selected_features,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        fig = px.bar(feature_importance, x='Importance', y='Feature',
                    orientation='h', title='Importância das Features')
        st.plotly_chart(fig, use_container_width=True)
        
        # Sugestões baseadas na importância
        st.write("### Recomendações Estratégicas")
        top_features = feature_importance.head(3)['Feature'].values
        
        for feature in top_features:
            if feature == 'Marketing':
                st.write(f"- **Marketing**: Investimentos em marketing têm alto impacto. Considere realocar orçamento para canais mais eficientes.")
            elif feature == 'Satisfacao_Cliente':
                st.write(f"- **Satisfação do Cliente**: Melhorar a experiência do cliente pode gerar aumento significativo nas vendas. Implemente programas de fidelização.")
            elif feature == 'Preco':
                st.write(f"- **Preço**: Ajustes estratégicos de preço podem otimizar vendas. Considere estratégias de precificação dinâmica.")
    
    # Simulador estratégico
    st.write("## Simulador Estratégico")
    st.write("Ajuste as variáveis para simular o impacto nas vendas:")
    
    input_values = {}
    cols = st.columns(3)
    
    for i, feature in enumerate(selected_features):
        with cols[i % 3]:
            input_values[feature] = st.slider(
                feature,
                float(df[feature].min()),
                float(df[feature].max()),
                float(df[feature].median())
            )
    
    if st.button("Calcular Projeção de Vendas"):
        input_df = pd.DataFrame([input_values])
        prediction = pipeline.predict(input_df)[0]
        avg_sales = df['Vendas'].mean()
        
        st.success(f"**Vendas projetadas:** {prediction:.2f}")
        
        if avg_sales > 0:
            diff = prediction - avg_sales
            pct_diff = (diff / avg_sales) * 100
            direction = "aumento" if diff > 0 else "redução"
            st.metric("Comparação com a média", 
                     f"{abs(pct_diff):.1f}% {direction}", 
                     delta_color="inverse" if diff < 0 else "normal")
            
            # Mostrar o que contribuiu para a diferença
            st.write("**Contribuição das Variáveis:**")
            
            # Calcular contribuição de cada feature
            if hasattr(model, 'feature_importances_'):
                contributions = {}
                avg_values = df[selected_features].mean()
                
                for feature in selected_features:
                    feature_diff = input_values[feature] - avg_values[feature]
                    if hasattr(model, 'coef_'):
                        contribution = feature_diff * model.coef_[list(selected_features).index(feature)]
                    else:
                        # Para modelos baseados em árvores, estimativa aproximada
                        contribution = feature_diff * model.feature_importances_[list(selected_features).index(feature)] * (y.max() - y.min())
                    
                    contributions[feature] = contribution
                
                # Ordenar por maior contribuição absoluta
                sorted_contrib = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
                
                for feature, contrib in sorted_contrib:
                    st.write(f"- **{feature}**: Contribuiu com {contrib:.2f} para a diferença ({'positivamente' if contrib > 0 else 'negativamente'})")

# 5. Painel de Controle (Dashboard)
def sales_dashboard(df):
    st.subheader("📈 Painel de Controle de Vendas")
    
    # Filtros
    st.sidebar.header("Filtros")
    
    date_cols = [col for col in df.columns if pd.api.types.is_datetime64_any_dtype(df[col])]
    if date_cols:
        date_col = st.sidebar.selectbox("Selecionar coluna de data:", date_cols)
        df[date_col] = pd.to_datetime(df[date_col])
        
        min_date = df[date_col].min()
        max_date = df[date_col].max()
        
        date_range = st.sidebar.date_input("Intervalo de datas:",
                                         [min_date, max_date],
                                         min_value=min_date,
                                         max_value=max_date)
        
        if len(date_range) == 2:
            mask = (df[date_col] >= pd.to_datetime(date_range[0])) & \
                  (df[date_col] <= pd.to_datetime(date_range[1]))
            df = df.loc[mask]
    
    # KPIs
    st.write("### Principais Métricas")
    
    col1, col2, col3, col4 = st.columns(4)
    
    if 'Vendas' in df.columns and np.issubdtype(df['Vendas'].dtype, np.number):
        total_sales = df['Vendas'].sum()
        avg_sales = df['Vendas'].mean()
        sales_count = len(df[df['Vendas'] > 0])
        sales_std = df['Vendas'].std()
        
        col1.metric("Vendas Totais", f"R${total_sales:,.2f}")
        col2.metric("Média por Venda", f"R${avg_sales:,.2f}")
        col3.metric("Número de Vendas", f"{sales_count:,}")
        col4.metric("Variabilidade", f"σ = {sales_std:,.2f}")
    
    # Visualizações temporais
    if date_cols and 'Vendas' in df.columns:
        st.write("### Tendência Temporal das Vendas")
        
        time_agg = st.selectbox("Agregação temporal:", 
                              ['Diária', 'Semanal', 'Mensal', 'Trimestral', 'Anual'])
        
        if time_agg == 'Diária':
            resample_freq = 'D'
        elif time_agg == 'Semanal':
            resample_freq = 'W'
        elif time_agg == 'Mensal':
            resample_freq = 'M'
        elif time_agg == 'Trimestral':
            resample_freq = 'Q'
        else:
            resample_freq = 'Y'
        
        time_df = df.set_index(date_col).resample(resample_freq)['Vendas'].sum().reset_index()
        
        fig = px.line(time_df, x=date_col, y='Vendas',
                     title=f"Vendas {time_agg.lower()} ao longo do tempo")
        st.plotly_chart(fig, use_container_width=True)
        
        # Decomposição temporal
        if len(time_df) >= 24:  # Mínimo de 2 anos para decomposição mensal
            if st.checkbox("Mostrar decomposição temporal"):
                fig = time_series_analysis(df, date_col, 'Vendas')
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
    
    # Distribuição de vendas por categoria
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(cat_cols) > 0 and 'Vendas' in df.columns:
        st.write("### Distribuição por Categoria")
        
        category = st.selectbox("Selecione a categoria para análise:", cat_cols)
        
        top_cats = df[category].value_counts().nlargest(10).index
        filtered_df = df[df[category].isin(top_cats)]
        
        fig = px.box(filtered_df, x=category, y='Vendas',
                    title=f"Distribuição de Vendas por {category}")
        st.plotly_chart(fig, use_container_width=True)
        
        # Heatmap de vendas por categoria e tempo
        if date_cols:
            heatmap_df = filtered_df.groupby([pd.Grouper(key=date_col, freq='M'), category])['Vendas'].sum().unstack()
            
            fig = px.imshow(heatmap_df.T, 
                           labels=dict(x="Data", y=category, color="Vendas"),
                           title=f"Vendas Mensais por {category}",
                           color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
    
    # Mapa de calor de correlação
    if len(df.select_dtypes(include=[np.number]).columns) > 1:
        st.write("### Correlações entre Variáveis")
        
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        
        fig = px.imshow(corr, text_auto=True, aspect="auto",
                       color_continuous_scale='RdBu_r',
                       zmin=-1, zmax=1,
                       labels=dict(color="Correlação"))
        st.plotly_chart(fig, use_container_width=True)

# Main App
def main():
    # Carregar dados
    df = load_data()
    
    # Sidebar com navegação
    st.sidebar.title("Navegação")
    analysis_option = st.sidebar.radio("Selecione a análise:", 
                                     ["📊 Painel de Controle", 
                                      "🔍 Análise Exploratória", 
                                      "📈 Análise de Correlação", 
                                      "🔮 Segmentação", 
                                      "🧠 Modelo Preditivo"])
    
    # Sidebar com informações do dataset
    st.sidebar.title("Informações do Dataset")
    st.sidebar.write(f"Total de registros: {len(df)}")
    st.sidebar.write(f"Total de variáveis: {len(df.columns)}")
    
    if st.sidebar.checkbox("Mostrar resumo dos dados"):
        st.sidebar.write(df.dtypes)
    
    # Executar análise selecionada
    if analysis_option == "📊 Painel de Controle":
        sales_dashboard(df)
    elif analysis_option == "🔍 Análise Exploratória":
        df = exploratory_analysis(df)
    elif analysis_option == "📈 Análise de Correlação":
        advanced_correlation_analysis(df)
    elif analysis_option == "🔮 Segmentação":
        clustered_data = advanced_clustering(df)
    elif analysis_option == "🧠 Modelo Preditivo":
        advanced_predictive_modeling(df)
    
    # Mostrar dados brutos se solicitado
    if st.sidebar.checkbox("Mostrar dados brutos"):
        st.write("## Dados Brutos")
        st.dataframe(df, use_container_width=True)

if __name__ == "__main__":
    main()
