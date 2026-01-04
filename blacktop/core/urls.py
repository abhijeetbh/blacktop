from django.urls import path
from . import views

app_name = 'core'

urlpatterns = [
    path('', views.index, name='index'),
    path('visualize/', views.visualize, name='visualize'),
    path('upload/', views.upload_file, name='upload_file'),
    path('api/tables/', views.api_list_tables, name='api_list_tables'),
    path('api/table_columns/', views.api_table_columns, name='api_table_columns'),
    path('api/chart_data/', views.api_chart_data, name='api_chart_data'),
    path('process/', views.process_pipeline, name='process_pipeline'),
    path('analyze/', views.analyze_page, name='analyze_page'),
    path('format/', views.format_page, name='format_page'),
]
