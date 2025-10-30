%hw2_q3
%k = [1,2,3,4]
close all
clear all


sig_r = 0.3;
%sigma x and y signify our confidence inthe origin as the location
sig_xy = 0.25;
%gen random xtrue:
ang = randn*2*pi;
place = rand;
x_true = place*cos(ang);
y_true = place*sin(ang);
%hold on
%plot(x_true,y_true, 'b^', 'MarkerSize', 12, 'LineWidth', 3)
c_levels = linspace(0, 200, 40);
%k = 1; %for testing before loop
for k = 1:4
%plot true coordinates and with k:
    figure(k)
    viscircles([0 0],1, 'LineStyle',':', 'LineWidth', 2);
    hold on
    plot(x_true,y_true, 'b^', 'MarkerSize', 12, 'LineWidth', 3)
    %pick points and plot:
     pts = zeros(1,k);
     pts(1) = rand(1,1)*2*pi; %gives us starting point
     div = 2*pi/k;
     for i = 2:k
         pts(i) = pts(i-1) + div;
     end
     x_land=cos(pts);
     y_land=sin(pts);
     hold on
     plot(x_land,y_land,'o', 'MarkerSize', 12, 'LineWidth', 3)

     %generate measurements:
     d_true = sqrt(((x_true - x_land).^2) + ((y_true - y_land).^2));
     r_true = d_true + sig_r*rand(1,k);
     while any(r_true < 0) 
         r_true = d_true + sig_r*rand(k,1);
     end
     %create range of vertical and horizontal corrdinates:
     h_meas = linspace(-2,2, 500);
     v_meas = linspace(-2,2, 500);
     [X, Y] = meshgrid(h_meas, v_meas);
     coord_levels = zeros(size(X));
     %contour for different coordinates:
     for i = 1:size(X,1)
         for j = 1:size(X,2)
            theta = [X(i,j); Y(i,j)];
            coord_levels(i,j) = Obj_fun(theta, r_true, [x_land; y_land], sig_r, sig_xy);
         end
     end
    figure(k)
    hold on 
    contour(X, Y, coord_levels, c_levels);
   
     %MAP objective:
    options = optimset('MaxFunEvals',1e4);
    theta_init = [0 0];
    theta_opt(k,:) = fminsearch(@(theta)Obj_fun(theta, r_true, [x_land; y_land], sig_r, sig_xy), theta_init, options);   

    
    figure(k)
    hold on
    plot(theta_opt(k, 1), theta_opt(k, 2), 'g*');
    title('Plot for K = ',k);
    xlabel('X')
    ylabel('Y')
end

%this is our maximizing function
%theta is candidate, res
function x = Obj_fun(theta, r, landmark, sig_r, sig_xy)
    xc = theta(1);
    yc = theta(2);
    
    x_land = landmark(1,:);
    y_land = landmark(2,:);

    d = sqrt(((xc - x_land).^2) + ((yc - y_land).^2));

    term_1 = 0.5*sum((r-d).^2./sig_r^2);
    term_2 = 0.5*((xc^2)/(sig_xy^2) + (yc^2/sig_xy^2));

    x = term_1 + term_2;
end