function B_i = rbfbasis(x, sigma)
    % evaluate even RBF basis
    % B_i(x) = exp(-(x - c_i)^2/sigma^2) + exp(-(x + c_i)^2/sigma^2)
    %knots = knots(:)';
    sigma = sigma(:)';
    x     = x(:);
    B_i   = exp(-abs(x)./sigma);%exp(-x.^2./sigma.^2);
    %B_i   = exp(-(x-knots).^2/sigma^2) + exp(-(x+knots).^2/sigma^2);
end