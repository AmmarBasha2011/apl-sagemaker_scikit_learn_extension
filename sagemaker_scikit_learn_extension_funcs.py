"""مولّد تلقائياً — مكتبة sagemaker_scikit_learn_extension لـ APL.

مكتبة sagemaker_sklearn_extension للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية sagemaker_sklearn_extension، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

SAGEMAKER_SCIKIT_LEARN_EXTENSION_FUNCS = {
    "ساجيماكير_سكليرن_يكستينسيون_ديكومبوسيتيون_روبوست_بكا_روبوست_PCA": "sagemaker_sklearn_extension.decomposition.robust_pca.RobustPCA",
    "ساجيماكير_سكليرن_يكستينسيون_ديكومبوسيتيون_روبوست_بكا_روبوست_PCA_ترانسفورم": "sagemaker_sklearn_extension.decomposition.robust_pca.RobustPCA.transform",
    "ساجيماكير_سكليرن_يكستينسيون_ديكومبوسيتيون_روبوست_بكا_روبوست_PCA_فيت": "sagemaker_sklearn_extension.decomposition.robust_pca.RobustPCA.fit",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_ستار_وفيرسامبلير_ستار_وفيرسامبلير": "sagemaker_sklearn_extension.contrib.taei.star_oversampler.StarOversampler",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_ستار_وفيرسامبلير_ستار_وفيرسامبلير_ديت_ن_إلى_عينة": "sagemaker_sklearn_extension.contrib.taei.star_oversampler.StarOversampler.det_n_to_sample",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_ستار_وفيرسامبلير_ستار_وفيرسامبلير_ريسامبل": "sagemaker_sklearn_extension.contrib.taei.star_oversampler.StarOversampler.resample",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_ستار_وفيرسامبلير_ستار_وفيرسامبلير_فيت": "sagemaker_sklearn_extension.contrib.taei.star_oversampler.StarOversampler.fit",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_لاتينت_سباك_وفيرسامبلير_لاتينت_سباك_وفيرسامبلير": "sagemaker_sklearn_extension.contrib.taei.latent_space_oversampler.LatentSpaceOversampler",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_لاتينت_سباك_وفيرسامبلير_لاتينت_سباك_وفيرسامبلير_حمّل_موديل": "sagemaker_sklearn_extension.contrib.taei.latent_space_oversampler.LatentSpaceOversampler.load_model",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_لاتينت_سباك_وفيرسامبلير_لاتينت_سباك_وفيرسامبلير_ريسامبل": "sagemaker_sklearn_extension.contrib.taei.latent_space_oversampler.LatentSpaceOversampler.resample",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_لاتينت_سباك_وفيرسامبلير_لاتينت_سباك_وفيرسامبلير_ساف_موديل": "sagemaker_sklearn_extension.contrib.taei.latent_space_oversampler.LatentSpaceOversampler.save_model",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_لاتينت_سباك_وفيرسامبلير_لاتينت_سباك_وفيرسامبلير_فيت": "sagemaker_sklearn_extension.contrib.taei.latent_space_oversampler.LatentSpaceOversampler.fit",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_لاتينت_سباك_وفيرسامبلير_لاتينت_سباك_وفيرسامبلير_فيت_ريسامبل": "sagemaker_sklearn_extension.contrib.taei.latent_space_oversampler.LatentSpaceOversampler.fit_resample",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_AE": "sagemaker_sklearn_extension.contrib.taei.models.AE",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_AE_ديكود": "sagemaker_sklearn_extension.contrib.taei.models.AE.decode",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_AE_فوروارد": "sagemaker_sklearn_extension.contrib.taei.models.AE.forward",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_AE_لوس": "sagemaker_sklearn_extension.contrib.taei.models.AE.loss",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_AE_ينكود": "sagemaker_sklearn_extension.contrib.taei.models.AE.encode",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_VAE": "sagemaker_sklearn_extension.contrib.taei.models.VAE",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_VAE_ديكود": "sagemaker_sklearn_extension.contrib.taei.models.VAE.decode",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_VAE_فوروارد": "sagemaker_sklearn_extension.contrib.taei.models.VAE.forward",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_VAE_لوس": "sagemaker_sklearn_extension.contrib.taei.models.VAE.loss",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_VAE_ينكود": "sagemaker_sklearn_extension.contrib.taei.models.VAE.encode",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_أساس_موديل": "sagemaker_sklearn_extension.contrib.taei.models.BaseModel",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_أساس_موديل_ديكود_عينة": "sagemaker_sklearn_extension.contrib.taei.models.BaseModel.decode_sample",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_أساس_موديل_فوروارد": "sagemaker_sklearn_extension.contrib.taei.models.BaseModel.forward",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_أساس_موديل_فيت": "sagemaker_sklearn_extension.contrib.taei.models.BaseModel.fit",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_موديلس_أساس_موديل_لوس": "sagemaker_sklearn_extension.contrib.taei.models.BaseModel.loss",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_ن_وتيلس_GBN": "sagemaker_sklearn_extension.contrib.taei.nn_utils.GBN",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_ن_وتيلس_GBN_فوروارد": "sagemaker_sklearn_extension.contrib.taei.nn_utils.GBN.forward",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_ن_وتيلس_لامبدا_سجل_سوفتماكس": "sagemaker_sklearn_extension.contrib.taei.nn_utils.LambdaLogSoftmax",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_ن_وتيلس_لامبدا_سجل_سوفتماكس_فوروارد": "sagemaker_sklearn_extension.contrib.taei.nn_utils.LambdaLogSoftmax.forward",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_ن_وتيلس_ويغت_ينيت": "sagemaker_sklearn_extension.contrib.taei.nn_utils.weight_init",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_ن_وتيلس_يمبيدينج_جينيراتور": "sagemaker_sklearn_extension.contrib.taei.nn_utils.EmbeddingGenerator",
    "ساجيماكير_سكليرن_يكستينسيون_كونتريب_تاي_ن_وتيلس_يمبيدينج_جينيراتور_فوروارد": "sagemaker_sklearn_extension.contrib.taei.nn_utils.EmbeddingGenerator.forward",
    "ساجيماكير_سكليرن_يكستينسيون_يمبوت_أساس_روبوست_ميسينج_ينديكاتور": "sagemaker_sklearn_extension.impute.base.RobustMissingIndicator",
    "ساجيماكير_سكليرن_يكستينسيون_يمبوت_أساس_روبوست_ميسينج_ينديكاتور_ترانسفورم": "sagemaker_sklearn_extension.impute.base.RobustMissingIndicator.transform",
    "ساجيماكير_سكليرن_يكستينسيون_يمبوت_أساس_روبوست_ميسينج_ينديكاتور_فيت": "sagemaker_sklearn_extension.impute.base.RobustMissingIndicator.fit",
    "ساجيماكير_سكليرن_يكستينسيون_يمبوت_أساس_روبوست_يمبوتير": "sagemaker_sklearn_extension.impute.base.RobustImputer",
    "ساجيماكير_سكليرن_يكستينسيون_يمبوت_أساس_روبوست_يمبوتير_ترانسفورم": "sagemaker_sklearn_extension.impute.base.RobustImputer.transform",
    "ساجيماكير_سكليرن_يكستينسيون_يمبوت_أساس_روبوست_يمبوتير_فيت": "sagemaker_sklearn_extension.impute.base.RobustImputer.fit",
    "ساجيماكير_سكليرن_يكستينسيون_يمبوت_أساس_هل_فينيت_نوميريك": "sagemaker_sklearn_extension.impute.base.is_finite_numeric",
}

SAGEMAKER_SCIKIT_LEARN_EXTENSION_CONSTS = {
}

IMPORT_MODULES = ['sagemaker_sklearn_extension', 'sagemaker_sklearn_extension.contrib.taei.latent_space_oversampler', 'sagemaker_sklearn_extension.contrib.taei.models', 'sagemaker_sklearn_extension.contrib.taei.nn_utils', 'sagemaker_sklearn_extension.contrib.taei.star_oversampler', 'sagemaker_sklearn_extension.decomposition.robust_pca', 'sagemaker_sklearn_extension.impute.base']
IMPORT_CHECK = r"(?<![\w.])(?:sagemaker_sklearn_extension)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

SAGEMAKER_SCIKIT_LEARN_EXTENSION_HELP = [
    "# sagemaker_scikit_learn_extension - مكتبة sagemaker_sklearn_extension للغة APL",
]

_SAGEMAKER_SCIKIT_LEARN_EXTENSION_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _sagemaker_scikit_learn_extension_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in SAGEMAKER_SCIKIT_LEARN_EXTENSION_CONSTS:
        return SAGEMAKER_SCIKIT_LEARN_EXTENSION_CONSTS[word]
    if word in SAGEMAKER_SCIKIT_LEARN_EXTENSION_FUNCS:
        return SAGEMAKER_SCIKIT_LEARN_EXTENSION_FUNCS[word] + (open_paren or "")
    return match.group(0)


def SAGEMAKER_SCIKIT_LEARN_EXTENSION_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _SAGEMAKER_SCIKIT_LEARN_EXTENSION_TOKEN.sub(_sagemaker_scikit_learn_extension_replace, text)
