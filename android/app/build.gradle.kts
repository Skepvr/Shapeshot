plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.skepvr.shapeshot"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.skepvr.shapeshot"
        minSdk = 26
        targetSdk = 35
        // Each GitHub build gets a higher number, so new APKs install over old ones.
        versionCode = (System.getenv("GITHUB_RUN_NUMBER") ?: "1").toInt()
        versionName = "1.0.${System.getenv("GITHUB_RUN_NUMBER") ?: "0"}"
    }

    signingConfigs {
        create("shared") {
            // Optional: your own private key from GitHub Secrets (see README-PHONE.md).
            val ks = System.getenv("SHAPESHOT_KEYSTORE")
            if (ks != null && File(ks).exists()) {
                storeFile = File(ks)
                storePassword = System.getenv("SHAPESHOT_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("SHAPESHOT_KEY_ALIAS")
                keyPassword = System.getenv("SHAPESHOT_KEY_PASSWORD")
            } else {
                // Shared key kept in the repo so every build can update the last one.
                storeFile = file("shapeshot-debug.keystore")
                storePassword = "android"
                keyAlias = "androiddebugkey"
                keyPassword = "android"
            }
        }
    }

    buildTypes {
        getByName("debug") {
            signingConfig = signingConfigs.getByName("shared")
        }
        getByName("release") {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("shared")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    lint {
        checkReleaseBuilds = false
        abortOnError = false
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("com.google.android.gms:play-services-code-scanner:16.1.0")
}
