function alpha = lsqRST(CtC, CtY)
    % fit spline coefficients to reynolds stress tensor
    %
    % Input:
    %   CtC     (:,:)       normal matrix
    %   CtY     (:,3,3)     
    arguments
        CtC     (:,:)   double
        CtY     (:,3,3) double
    end

    n_basis     = size(CtC,2);

    function [f, grad] = objective(x)
        x       = reshape(x, n_basis, 6);
        L       = zeros(3, 3, n_basis);
        L(1,1,:)= x(:,1);
        L(2,2,:)= x(:,2);
        L(3,3,:)= x(:,3);
        L(1,2,:)= x(:,4);
        L(1,3,:)= x(:,5);
        L(2,3,:)= x(:,6);
        H       = pagemtimes(L, 'none', L, 'transpose');
        H       = permute(H, [3 1 2]);
        f       = dot(H, pagemtimes(CtC, H) - 2*CtY, 1);
        dfdH    = 2*pagemtimes(CtC, H) - 2*CtY;

        f     = sum(f, 'all');
        grad    = sum(grad, [2 3]);
    end
   
    %% solve optimisation problem
    opts        = optimoptions('fmincon','Display','final');
    x0          = zeros(n_basis,6);
    x_lb        = [-inf(n_basis,3); zeros(n_basis,3)];
    x1          = fmincon(@objective, x0, [], [], [], [], x_lb, [], [], opts); 
    
    %% find spline coefficients from solution
    L1          = zeros(3, 3, n_basis);
    L1(1,1,:)   = x1(:,1);
    L1(2,2,:)   = x1(:,2);
    L1(3,3,:)   = x1(:,3);
    L1(1,2,:)   = x1(:,4);
    L1(1,3,:)   = x1(:,5);
    L1(2,3,:)   = x1(:,6);
    alpha       = pagemtimes(L1, 'none', L1, 'transpose');
    alpha       = permute(alpha, [3 1 2]);
end
