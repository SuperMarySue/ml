""" 
 机器学习综合练习题 
 包含特征工程、模型训练、评估指标相关代码 
 代码中存在多处待测试的缺陷，请找出并修复 
 """ 
 
import numpy as np 
import pandas as pd 
from sklearn.model_selection import train_test_split, cross_val_score 
from sklearn.preprocessing import StandardScaler, LabelEncoder 
from sklearn.impute import SimpleImputer 
from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier 
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix 
from sklearn.feature_selection import SelectKBest, f_classif 
from sklearn.pipeline import Pipeline 
import warnings 
warnings.filterwarnings('ignore') 
 
# ==================== 待测试代码部分 ==================== 
# 以下代码中存在多个缺陷，需要找出并修复 
 
class MachineLearningPipeline: 
    """ 
    机器学习流水线类 
    存在多处待测试的问题 
    """ 
 
    def __init__(self, model_type='random_forest', test_size=0.2, random_state=42): 
        self.model_type = model_type 
        self.test_size = test_size 
        self.random_state = random_state 
        self.model = None 
        self.scaler = StandardScaler() 
        self.feature_selector = None 
        self.label_encoders = {} 
 
    def load_and_preprocess(self, data_path=None, data=None): 
        """ 
        数据加载和预处理 
        缺陷：缺失值处理、异常值处理、特征编码存在问题 
        """ 
        if data is not None: 
            df = data.copy() 
        elif data_path is not None: 
            df = pd.read_csv(data_path) 
        else: 
            # 生成示例数据 
            np.random.seed(self.random_state) 
            n_samples = 1000 
 
            # 特征 - 转换为浮点型以支持NaN 
            age = np.random.randint(18, 80, n_samples).astype(float) 
            income = np.random.normal(50000, 20000, n_samples) 
            education = np.random.choice(['high_school', 'bachelor', 'phd'], n_samples) 
            employment_years = np.random.randint(0, 40, n_samples) 
            debt_ratio = np.random.uniform(0, 1, n_samples) 
 
            # 引入缺失值 
            age[:50] = np.nan 
            income[100:150] = np.nan 
            debt_ratio[200:220] = np.nan 
 
            # 目标变量 
            # 使用pandas的Series处理，避免np.where的类型问题
            age_series = pd.Series(age)
            target = ((age_series.fillna(age_series.mean()) > 40).astype(int) & 
                     (pd.Series(income) > 50000)).astype(int) 
 
            df = pd.DataFrame({ 
                'age': age, 
                'income': income, 
                'education': education, 
                'employment_years': employment_years, 
                'debt_ratio': debt_ratio, 
                'target': target 
            }) 
 
        # ======== 修复缺陷2：异常值处理 - 对所有情况统一使用3倍标准差裁剪income 
        # 对外部加载的数据也进行异常值处理 
        if 'income' in df.columns:
            mean_inc = df['income'].mean(skipna=True)
            std_inc = df['income'].std(skipna=True)
            df['income'] = df['income'].clip(mean_inc - 3 * std_inc, mean_inc + 3 * std_inc)
 
        # ======== 修复缺陷1：缺失值处理 - 根据特征类型分别处理 
        # 分离数值特征和分类特征 
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist() 
        categorical_features = df.select_dtypes(exclude=[np.number]).columns.tolist() 
        if 'target' in categorical_features:
            categorical_features.remove('target')
        if 'target' in numeric_features:
            numeric_features.remove('target')
        
        # 数值特征用均值填充 
        numeric_imputer = SimpleImputer(strategy='mean') 
        df[numeric_features] = numeric_imputer.fit_transform(df[numeric_features]) 
 
        # 分类特征用众数填充（如果有分类特征的话）
        if categorical_features: 
            categorical_imputer = SimpleImputer(strategy='most_frequent') 
            df[categorical_features] = categorical_imputer.fit_transform(df[categorical_features]) 
 
        # ======== 修复缺陷3：特征编码 - 处理未见类别问题 
        categorical_features = ['education'] 
        for feature in categorical_features: 
            if feature in df.columns: 
                le = LabelEncoder() 
                # 先转换为字符串并拟合 
                df[feature] = df[feature].astype(str) 
                le.fit(df[feature]) 
                df[feature] = le.transform(df[feature]) 
                self.label_encoders[feature] = le 
 
        # 缺陷4：特征工程缺失 - 应该创建交互特征但未实现 
        # TODO: 应该创建年龄和工作年限的交互特征 
 
        return df 
 
    def feature_engineering(self, df): 
        """ 
        特征工程 
        缺陷：特征缩放、特征选择存在问题 
        """ 
        X = df.drop('target', axis=1) 
        y = df['target'] 
 
        # 缺陷5：特征缩放应用错误 
        # 应该先划分训练集和测试集，再分别缩放 
        X_scaled = self.scaler.fit_transform(X) 
 
        # 缺陷6：特征选择使用错误的参数 
        # k值设置不合理，应该根据特征数量动态调整 
        self.feature_selector = SelectKBest(score_func=f_classif, k=3) # 固定k=3不合理 
        X_selected = self.feature_selector.fit_transform(X_scaled, y) 
 
        return X_selected, y 
 
    def split_data(self, X, y): 
        """ 
        数据划分 
        缺陷：划分方式存在问题 
        """ 
        # 缺陷7：没有设置stratify参数，导致类别不平衡问题 
        X_train, X_test, y_train, y_test = train_test_split( 
            X, y, test_size=self.test_size, random_state=self.random_state 
        ) 
        return X_train, X_test, y_train, y_test 
 
    def train_model(self, X_train, y_train): 
        """ 
        模型训练 
        缺陷：模型参数设置、异常处理存在问题 
        """ 
        # 缺陷8：模型选择逻辑不完整 
        if self.model_type == 'random_forest': 
            # 缺陷9：随机森林参数设置不合理 
            self.model = RandomForestClassifier( 
                n_estimators=100, 
                max_depth=5, 
                min_samples_split=5, 
                min_samples_leaf=2, 
                random_state=self.random_state 
            ) 
        elif self.model_type == 'logistic_regression': 
            self.model = LogisticRegression( 
                max_iter=1000, 
                random_state=self.random_state 
            ) 
        elif self.model_type == 'gradient_boosting': 
            self.model = GradientBoostingClassifier( 
                n_estimators=100, 
                learning_rate=0.1, 
                max_depth=3, 
                random_state=self.random_state 
            ) 
        else: 
            # 缺陷10：默认模型处理不当 
            self.model = RandomForestClassifier() 
 
        # 缺陷11：没有处理类别不平衡问题 
        self.model.fit(X_train, y_train) 
        return self.model 
 
    def evaluate_model(self, X_test, y_test): 
        """ 
        模型评估 
        缺陷：评估指标计算和使用存在问题 
        """ 
        # 缺陷12：预测概率时可能出现错误 
        y_pred = self.model.predict(X_test) 
        y_pred_proba = self.model.predict_proba(X_test)[:, 1] if hasattr(self.model, 'predict_proba') else y_pred 
 
        # 缺陷13：评估指标计算存在逻辑错误 
        metrics = { 
            'accuracy': accuracy_score(y_test, y_pred), 
            'precision': precision_score(y_test, y_pred, average='binary'), # 对于多分类会出错 
            'recall': recall_score(y_test, y_pred, average='binary'), # 对于多分类会出错 
            'f1': f1_score(y_test, y_pred, average='binary'), # 对于多分类会出错 
            'roc_auc': roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) == 2 else None 
        } 
 
        # 缺陷14：混淆矩阵输出格式问题 
        cm = confusion_matrix(y_test, y_pred) 
        metrics['confusion_matrix'] = cm.tolist() # 转换为列表便于输出 
 
        # 缺陷15：交叉验证缺失 
        # TODO: 应该添加交叉验证评估 
 
        return metrics 
 
    def run_pipeline(self, data=None): 
        """ 
        运行完整流水线 
        """ 
        # 加载数据 
        df = self.load_and_preprocess(data=data) 
 
        # 特征工程 
        X_selected, y = self.feature_engineering(df) 
 
        # 划分数据 
        X_train, X_test, y_train, y_test = self.split_data(X_selected, y) 
 
        # 训练模型 
        self.train_model(X_train, y_train) 
 
        # 评估模型 
        metrics = self.evaluate_model(X_test, y_test) 
 
        return metrics, self.model 
 
 
# ==================== 测试代码 ==================== 
 
if __name__ == "__main__": 
    # 创建流水线并运行 
    pipeline = MachineLearningPipeline() 
    metrics, model = pipeline.run_pipeline() 
    
    print("模型评估结果：") 
    for metric, value in metrics.items(): 
        if metric != 'confusion_matrix': 
            print(f"{metric}: {value:.4f}") 
        else: 
            print(f"{metric}: {value}")