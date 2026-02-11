#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/video/video.hpp>

#include <iostream>
#include <csignal>
#include <cmath>
#include <unordered_map>

#define VERBOSE false

bool end_program = false;

void handleSignal(int signal) {
  if (signal == SIGINT) {
    std::cout << "Ending program." << std::endl;
    end_program = true;
  }
}

void savePoseKITTI(FILE *pFile, cv::Mat Pose) {
  if (pFile && Pose.rows == 4 && Pose.cols == 4 && Pose.type() == CV_64F) {
    fprintf(pFile, "%e %e %e %e %e %e %e %e %e %e %e %e\r\n",
            Pose.at<double>(0,0), Pose.at<double>(0,1), Pose.at<double>(0,2), Pose.at<double>(0,3),
            Pose.at<double>(1,0), Pose.at<double>(1,1), Pose.at<double>(1,2), Pose.at<double>(1,3),
            Pose.at<double>(2,0), Pose.at<double>(2,1), Pose.at<double>(2,2), Pose.at<double>(2,3));
  }
}

/*
void findMatches(
  cv::Mat image0, cv::Mat image1,
  std::vector<cv::Point2f> &features0,
  std::vector<cv::Point2f> &matches0, std::vector<cv::Point2f> &matches1, std::vector<cv::Point2f> &matchesF
  ) {

  std::vector<uchar> status;
  std::vector<float> err;

  std::vector<cv::Point2f> features1;

  cv::calcOpticalFlowPyrLK(
    image0,
    image1,
    features0,
    features1,
    status,
    err
  );

  for (int i = 0; i < status.size(); i++) {
    if (status[i]) {
      matches0.push_back(features0[i]);
      matches1.push_back(features1[i]);
    } else {
      matchesF.push_back(features0[i]);
    }
  }
}
*/

void keypointsToPoints(
  std::vector<cv::KeyPoint> &kpts1,
  std::vector<cv::KeyPoint> &kpts2,
  std::vector<cv::KeyPoint> &kpts3,
  std::vector<cv::DMatch> &matches1to2,
  std::vector<cv::DMatch> &matches2to3,
  std::vector<cv::Point2d> &pts1,
  std::vector<cv::Point2d> &pts2,
  std::vector<cv::Point2d> &pts3
) {

  std::unordered_map<int, cv::DMatch *> map2to3;

  for (cv::DMatch &match : matches2to3)
    map2to3[match.queryIdx] = &match;

  for (cv::DMatch &match : matches1to2) {

    int idx1 = match.queryIdx;
    int idx2 = match.trainIdx;

    auto match2to3_iterator = map2to3.find(idx2);
    if (match2to3_iterator == map2to3.end()) continue;

    int idx3 = match2to3_iterator->second->trainIdx;

    pts1.push_back(kpts1[idx1].pt);
    pts2.push_back(kpts2[idx2].pt);
    pts3.push_back(kpts3[idx3].pt);
  }
}

void applyFilters(
  std::vector<cv::Point2d> &ptsL,
  std::vector<cv::Point2d> &ptsR,
  std::vector<cv::Point2d> &pts_other,
  double threshold
  ) {

  std::vector<cv::Point2d> ptsL_temp;
  std::vector<cv::Point2d> ptsR_temp;
  std::vector<cv::Point2d> pts_other_temp;

  for (int i = 0; i < ptsL.size(); i++) {
    if ((std::abs(ptsL[i].y - ptsR[i].y) < threshold) &&
        (ptsL[i].x - ptsR[i].x > 0)) {
      ptsL_temp.push_back(ptsL[i]);
      ptsR_temp.push_back(ptsR[i]);
      pts_other_temp.push_back(pts_other[i]);
    }
  }

  ptsL = ptsL_temp;
  ptsR = ptsR_temp;
  pts_other = pts_other_temp;
}

/*
void keepCorrespondingMatches(
  std::vector<cv::Point2f> &matches0,
  std::vector<cv::Point2f> &matches0P,
  std::vector<cv::Point2f> &matches0P_prev,
  float epsilon
  ) {

    std::vector<cv::Point2f> matches0_temp;
    std::vector<cv::Point2f> matches0P_temp;
    std::vector<cv::Point2f> matches0P_prev_temp;

    for (int i = 0; i < matches0.size(); i++) {
      for (int j = 0; j < matches0P.size(); j++) {
        if (std::abs(matches0[i].x - matches0P[j].x) < epsilon &&
            std::abs(matches0[i].y - matches0P[j].y) < epsilon) {
              matches0P_prev_temp.push_back(matches0P_prev[j]);
              matches0P_temp.push_back(matches0P[j]);
              matches0_temp.push_back(matches0[i]);
              break;
        }
      }
    }
  
  matches0 = matches0_temp;
  matches0P = matches0P_temp;
  matches0P_prev = matches0P_prev_temp;
}
*/


void triangulate3DPoints(
  std::vector<cv::Point2d> &points_2d_left,
  std::vector<cv::Point2d> &points_2d_right,
  std::vector<cv::Point3d> &points_3d,
  float f,
  float cx,
  float cy,
  float B
  ) {

    /*
    X = ((xl - cx) * Z) / f
    Y = ((yl - cy) * Z) / f
    Z = (f * B) / d
    */

    float X, Y, Z;
    float xl, yl, d;

    for (int i = 0; i < points_2d_left.size(); i++) {
      
      xl = points_2d_left[i].x;
      yl = points_2d_left[i].y;
      d = xl - points_2d_right[i].x;

      Z = (f * B) / d;
      X = ((xl - cx) * Z) / f;
      Y = ((yl - cy) * Z) / f;

      points_3d.push_back(cv::Point3f(X, Y, Z));
    }
}

int main(int argc, char** argv) {

  signal(SIGINT, handleSignal);

  cv::Mat P0, P1;  //projection matrices for left and right camera

  int sequence = 7; //select KITTI sequence

  //use data from KITTI calib.txt file in sequences to set projection matrices (images are rectified!)
  if (sequence > 3) {
    double p0[12] = {7.070912000000e+02, 0.000000000000e+00, 6.018873000000e+02, 0.000000000000e+00,
                     0.000000000000e+00, 7.070912000000e+02, 1.831104000000e+02, 0.000000000000e+00,
                     0.000000000000e+00, 0.000000000000e+00, 1.000000000000e+00, 0.000000000000e+00};
    double p1[12] = {7.070912000000e+02, 0.000000000000e+00, 6.018873000000e+02, -3.798145000000e+02,
                     0.000000000000e+00, 7.070912000000e+02, 1.831104000000e+02, 0.000000000000e+00,
                     0.000000000000e+00, 0.000000000000e+00, 1.000000000000e+00, 0.000000000000e+00};
    P0 = cv::Mat(3, 4, CV_64F, p0);
    P1 = cv::Mat(3, 4, CV_64F, p1);
  }
  
  //camera matrix is the same for left and right camera
  cv::Mat cameraMatrix = P0(cv::Rect(0, 0, 3, 3)).clone();

  double f = P1.at<double>(0,0);
  double cu = P1.at<double>(0,2);
  double cv = P1.at<double>(1,2);
  double base = -P1.at<double>(0,3) / P1.at<double>(0,0);

  std::cout << "focal range: " << f << std::endl;
  std::cout << "principal point cu: " << cu << std::endl;
  std::cout << "principal point cv: " << cv << std::endl;
  std::cout << "baseline: " << base << std::endl;

  int name_counter = 0;
  char name[1024];

  cv::Mat image0, image1;

  //Current camera pose
  cv::Mat Pose=cv::Mat::eye(4, 4, CV_64F);

  //open file for writing the results
  FILE *pResults = NULL;
  char filename[1024];
  sprintf(filename, "/home/fran/3drv-labs3n4/lab4/output/%.2d.txt", sequence);
  pResults = fopen(filename, "w");

  bool pnp_success = false;

  //Feature detection parameters
  cv::Ptr<cv::ORB> orb = cv::ORB::create(10000);
  std::vector<cv::KeyPoint> keypoints0, keypoints1, keypoints0_prev, keypoints1_prev;
  cv::Mat descriptors0, descriptors1, descriptors0_prev, descriptors1_prev;

  //feature matching parameters
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  std::vector<cv::DMatch> matchesPrevLPrevR, matchesCurrLPrevL;

  //filter parameters
  double epipolar_threshold = 20.0;

  //2D points
  std::vector<cv::Point2d> points2d0, points2d0_prev, points2d1_prev;

  //3D points
  std::vector<cv::Point3d> points3d;

  //Transformation matrices
  cv::Mat R, Rvec, t, SE3;

  while (!end_program) {

    //LOAD IMAGES

    //load left image
    sprintf(name, "/home/fran/3drv-labs3n4/data/lab4/%.2d/image_0/%.6d.png", sequence, name_counter);
    image0 = cv::imread(name, cv::IMREAD_GRAYSCALE);
    if (image0.data == NULL ) {
      std::cout << "could not read " << name << std::endl;
      break;
    }
    //load right image
    sprintf(name, "/home/fran/3drv-labs3n4/data/lab4/%.2d/image_1/%.6d.png", sequence, name_counter);
    image1 = cv::imread(name, cv::IMREAD_GRAYSCALE);
    if (image1.data == NULL ) {
      std::cout << "could not read " << name << std::endl;
      break;
    }

    if (name_counter % 10 == 0) {
      std::cout << "Working on " << sequence << " - " << name_counter << std::endl;
    }

    if (name_counter == 0) {
      //For the first image, detecting and saving features as previous, as well as saving pose
      orb->detectAndCompute(image0, cv::noArray(), keypoints0, descriptors0);
      orb->detectAndCompute(image1, cv::noArray(), keypoints1, descriptors1);
      keypoints0_prev = keypoints0;
      keypoints1_prev = keypoints1;
      descriptors0_prev = descriptors0;
      descriptors1_prev = descriptors1;
      savePoseKITTI(pResults, Pose);
      name_counter++;
      continue;
    }

    //Detecting features in current left and right image
      //cv::goodFeaturesToTrack(image0, features0, feature_n, quality, min_dist);
    orb->detectAndCompute(image0, cv::noArray(), keypoints0, descriptors0);
    orb->detectAndCompute(image1, cv::noArray(), keypoints1, descriptors1);

    if (descriptors0.empty() || descriptors1.empty()) {
      name_counter++;
      continue;
    }

    //Matching current and previous left features
      //findMatches(image0, image0_prev, features0, matches0P, matches0P_prev, fails_prev);
    matcher.match(descriptors0, descriptors0_prev, matchesCurrLPrevL);
    if (VERBOSE) std::cout << "currL - prevL matches: " << matchesCurrLPrevL.size() << std::endl;

    //Matching previous left and right features
      //findMatches(image0, image1, features0, matches0, matches1, fails);
    matcher.match(descriptors0_prev, descriptors1_prev, matchesPrevLPrevR);
    if (VERBOSE) std::cout << "prevL - prevR matches: " << matchesPrevLPrevR.size() << std::endl;

    //Getting points from keypoints and matches and leaving only relevant points in consideration
    points2d0.clear();
    points2d0_prev.clear();
    points2d1_prev.clear();
    keypointsToPoints(keypoints0, keypoints0_prev, keypoints1_prev, matchesCurrLPrevL, matchesPrevLPrevR, points2d0, points2d0_prev, points2d1_prev);
    if (VERBOSE) std::cout << "pts: " << points2d0.size() << " " << points2d0_prev.size() << " " << points2d1_prev.size() << std::endl;

    //Saving keypoints and descriptors for the next loop iteration
    keypoints0_prev = keypoints0;
    keypoints1_prev = keypoints1;
    descriptors0_prev = descriptors0;
    descriptors1_prev = descriptors1;

    //Checking if epipolar constraint is fulfilled and if disparity is positive
    applyFilters(points2d0_prev, points2d1_prev, points2d0, epipolar_threshold);
    if (VERBOSE) std::cout << "after filters: " << points2d0.size() << " " << points2d0_prev.size() << " " << points2d1_prev.size() << std::endl;

    //PROJECT CURRENT MATCHES TO 3D
    points3d.clear();
    triangulate3DPoints(points2d0_prev, points2d1_prev, points3d, f, cu, cv, base);
    if (VERBOSE) std::cout << "after triangulation: " << points2d0.size() << " " << points3d.size() << " " << std::endl;

    //PREPARE ROTATION MATRIX AND TRANSLATION VECTOR TO BE SET BY THE METHOD
    R = cv::Mat::eye(3, 3, CV_64F);
    Rvec = cv::Mat::zeros(3, 1, CV_64F);
    t = cv::Mat::zeros(3, 1, CV_64F);
  
    //MINIMIZE REPROJECTION ERROR OF 3D POINTS FROM THE CURRENT FRAME INTO 2D POINTS OF THE PREVIOUS FRAME USING PnP

    //std::cout << "points3d: " << points3d.size() << std::endl;
    //std::cout << "matches0P_prev: " << matches0P_prev.size() << std::endl;

    if (points3d.size() < 6) {
      if (VERBOSE) std::cout << "Not enough points for PnP: " << points3d.size() << std::endl;
      name_counter++;
      continue;
    }

    //cv::Mat inliers;
    pnp_success = cv::solvePnPRansac(
      points3d,
      points2d0,
      cameraMatrix,
      cv::Mat(),
      Rvec,
      t
      //,false, 100, 8.0, 0.99, inliers
    );

    //std::cout << "PnP inliers: " << inliers.rows << " / " << points3d.size() << std::endl;

    if (!pnp_success) {
      if (VERBOSE) std::cout << "PnP failure!" << std::endl;
      name_counter++;
      continue;
    }

    cv::Rodrigues(Rvec, R);

    //Construct SE3 matrix from rotation matrix and translation vector
    SE3 = cv::Mat::eye(4, 4, CV_64F);
    R.copyTo(SE3(cv::Rect(0, 0, 3, 3)));
    SE3.at<double>(0, 3) = t.at<double>(0);
    SE3.at<double>(1, 3) = t.at<double>(1);
    SE3.at<double>(2, 3) = t.at<double>(2);

    //Concatenate last transform to get current pose
    Pose *= SE3.inv();

    //Save current pose to file in a KITTI format
    savePoseKITTI(pResults, Pose);

    name_counter++;
  }

  if (pResults) {
    fclose (pResults);
    std::cout << "results written to " << filename << std::endl;
  }

  return 0;
}
